from utils import cal_param_size, cal_multi_adds, AverageMeter, adjust_lr, DistillKL, correct_num
import random
import time
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.nn.functional as F

import os
import shutil
import argparse
import numpy as np
from distiller_zoo import FeatureKLLoss, FeatureMSELoss
from rl_runtime import capture_rng, reward_forward_context, PolicyStats, write_policy_stats


def get_actions(agent_pred):
    batch_size = agent_pred.size(0)
    teacher_num = agent_pred.size(1)
    index = torch.randint(teacher_num, (batch_size,), device=agent_pred.device)
    random_select = F.one_hot(index, num_classes=teacher_num).to(agent_pred)
    actions = (agent_pred >= 0.5).to(agent_pred)
    is_random = (actions.sum(1) == 0)[:, None].to(agent_pred)
    actions = actions + random_select * is_random
    return actions


def normalize_rewards(rewards, eps=1e-8):
    """Keep v1's literal Eq. (8) convention for the reward-timing ablation.

    For negative rewards these values can all be positive. The shared detached
    baseline cancels from the gradient of our sum-to-one linear policy objective.
    """
    reward_min = rewards.min(dim=1, keepdim=True).values
    reward_max = rewards.max(dim=1, keepdim=True).values
    normalized = (rewards - reward_min) / (reward_max - reward_min + eps)
    advantage = normalized - rewards.mean(dim=1, keepdim=True)
    return advantage.detach()


def train_agent(args, epoch, agent_state, agent_rewards, logits_agent_actions,
                feature_agent_actions, agent, agent_optimizer):
    """v1 reward-maximizing surrogate: -mean_batch(sum_teacher(A * w)).

    This follows the paper's reward-maximization prose, not its printed minus
    update sign. Historical actions are not log-probabilities or loss targets.
    Retain the objective unchanged to isolate reward timing in v2.
    """
    agent.train()
    agent_loss = AverageMeter('agent_loss', ':.4e')
    steps = 0

    for state, rewards, logits_actions, feature_actions in zip(
            agent_state, agent_rewards, logits_agent_actions, feature_agent_actions):
        agent_pred = agent(state)
        agent_optimizer.zero_grad()

        loss_logits = -(agent_pred[0] * rewards).sum(dim=-1).mean()
        loss_feature = -(agent_pred[1] * rewards).sum(dim=-1).mean()
        loss = loss_logits + loss_feature
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite agent loss')
        loss.backward()
        agent_optimizer.step()
        steps += 1

        agent_loss.update(loss.item(), logits_actions.size(0))

    if args.rank == 0:
        args.logger.info('Epoch:{}, agent Loss:{:.6f}'.format(epoch, agent_loss.avg))
    agent.eval()
    return steps


@torch.no_grad()
def compute_teacher_rewards(args, logits, trans_features, teacher_logits,
                            teacher_features, targets, criterion_div, feat_kd_func):
    sample_ce = F.cross_entropy(logits, targets, reduction='none')
    rewards = []
    for idx, teacher_logit in enumerate(teacher_logits):
        kd = criterion_div(logits, teacher_logit, unreduce=True)
        feature = feat_kd_func(trans_features[idx], teacher_features[idx])
        rewards.append(-(args.ce_weight * sample_ce + args.kd_weight * kd
                         + args.feat_weight * feature))
    result = torch.stack(rewards, dim=1)
    if not torch.isfinite(result).all():
        raise FloatingPointError('Non-finite teacher reward')
    return result

def get_agent_state(trans_student_features, teacher_embeddings, logits, teacher_logits, targets, criterion_div):
    trans_student_embeddings = []
    for idx in range(len(trans_student_features)):
        trans_student_embedding = F.adaptive_avg_pool2d(trans_student_features[idx], (1,1))
        trans_student_embedding = trans_student_embedding.view(trans_student_embedding.size(0), -1)
        trans_student_embeddings.append(trans_student_embedding)

    teacher_infos = []
    t_ces = []
    t_s_feat_div = []
    t_s_logit_div = []
    for idx in range(len(teacher_embeddings)):            
        feat_cos_sim = F.cosine_similarity(trans_student_embeddings[idx], teacher_embeddings[idx]).unsqueeze(-1)
        t_s_feat_div.append(feat_cos_sim)
        logit_kl = criterion_div(logits, teacher_logits[idx], unreduce=True).unsqueeze(-1)
        t_s_logit_div.append(logit_kl)
        teachers_ce = F.cross_entropy(teacher_logits[idx], targets, reduction='none').unsqueeze(-1)
        t_ces.append(teachers_ce)
        teacher_info = torch.cat([feat_cos_sim, logit_kl, teachers_ce, teacher_embeddings[idx], teacher_logits[idx]], dim=1).detach()
        teacher_infos.append(teacher_info)
    t_ces = torch.cat(t_ces, dim=1).detach()
    t_s_logit_div = torch.cat(t_s_logit_div, dim=1).detach()
    t_s_feat_div = torch.cat(t_s_feat_div, dim=1).detach()
    return teacher_infos, t_ces, t_s_logit_div, t_s_feat_div


def train_avg(train_loader, model, criterion_list, optimizer, epoch, device, 
          args, feat_trans, teacher_models):
    
    train_loss = AverageMeter('train_loss', ':.4e')
    train_loss_cls = AverageMeter('train_loss_cls', ':.4e')
    train_loss_kd = AverageMeter('train_loss_kd', ':.4e')
    train_loss_feat = AverageMeter('train_loss_feat', ':.4e')

    top1_num = 0
    top5_num = 0
    total = 0

    lr = adjust_lr(optimizer, epoch, args)

    start_time = time.time()
    criterion_ce = criterion_list[0]
    criterion_div = criterion_list[1]

    model.train()
    feat_trans.train()
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        batch_start_time = time.time()
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        features, logits = model(inputs, is_feat=True) 
        trans_student_features = feat_trans(features[-2])
        
        teacher_logits = []
        teacher_features = []
        teacher_embeddings = []
        with torch.no_grad():
            all_teacher_info = []
            for t_model in teacher_models:
                t_features, t_logits = t_model(inputs, is_feat=True)
                t_feature = t_features[-1]
                t_feature = t_feature.detach() 
                t_logits = t_logits.detach() 
                
                teacher_features.append(t_features[-2])
                teacher_logits.append(t_logits)
                teacher_embeddings.append(t_features[-1])

        loss_cls = criterion_ce(logits, targets)
        
        loss_kd = logits.new_zeros(())
        for idx in range(len(teacher_models)):
            loss_kd = loss_kd + criterion_div(logits, teacher_logits[idx].detach())
        loss_kd = loss_kd / len(teacher_models)
        loss_feat = logits.new_zeros(())
        
        if args.feat_kd == 'mse':
            feat_kd_func = FeatureMSELoss()
        elif args.feat_kd == 'kl':
            feat_kd_func = FeatureKLLoss(args.kd_T)

        for idx in range(len(teacher_models)):
            loss_feat = loss_feat +  (feat_kd_func(trans_student_features[idx], teacher_features[idx])).mean()
        loss_feat = loss_feat / len(teacher_models)
        loss_feat = args.feat_weight * loss_feat
        
        loss = getattr(args, 'ce_weight', 1) * loss_cls + getattr(args, 'kd_weight', 1) * loss_kd + loss_feat
        loss.backward()
        optimizer.step()
        
        train_loss.update(loss.item(), inputs.size(0))
        train_loss_cls.update(loss_cls.item(), inputs.size(0))
        train_loss_kd.update(loss_kd.item(), inputs.size(0))
        train_loss_feat.update(loss_feat.item(), inputs.size(0))
        
        top1, top5 = correct_num(logits, targets, topk=(1, 5))
        top1_num += top1
        top5_num += top5
        total += targets.size(0)

        if args.rank == 0:
            print('Epoch:{}, batch_idx:{}/{}, lr:{:.5f}, Duration:{:.2f}, CLS Loss:{:.2f},' 
                'KD Loss:{:.2f}, Feature Loss:{:.2f}, Top-1 Acc:{:.2f}'.format(
                epoch, batch_idx, len(train_loader), lr, time.time()-batch_start_time, 
                train_loss_cls.avg, train_loss_kd.avg, train_loss_feat.avg, 
                (top1_num/total*100.).item()))
    
    acc1 = top1_num / total
    acc5 = top5_num / total

    if args.rank == 0:
        args.logger.info('Epoch:{}\t lr:{:.4f}\t Duration:{:.3f}'
                    '\n Train_loss:{:.5f}'
                    '\t Train_loss_cls:{:.5f}'
                    '\t Train_loss_kd:{:.5f}'
                    '\t Train_loss_feat:{:.5f}'
                    '\nTrain top-1 accuracy:{:.2f}'
                    .format(epoch, lr, time.time() - start_time,
                            train_loss.avg,
                            train_loss_cls.avg,
                            train_loss_kd.avg,
                            train_loss_feat.avg,
                            acc1*100.))



def train(train_loader, model, criterion_list, optimizer, epoch, device, 
          args, agent, feat_trans, teacher_models, agent_optimizer):
    
    train_loss = AverageMeter('train_loss', ':.4e')
    train_loss_cls = AverageMeter('train_loss_cls', ':.4e')
    train_loss_kd = AverageMeter('train_loss_kd', ':.4e')
    train_loss_feat = AverageMeter('train_loss_feat', ':.4e')

    top1_num = 0
    top5_num = 0
    total = 0

    lr = adjust_lr(optimizer, epoch, args)

    start_time = time.time()
    criterion_ce = criterion_list[0]
    criterion_div = criterion_list[1]

    model.train()
    feat_trans.train()
    for teacher in teacher_models:
        teacher.eval()
    agent.eval()
    stats = PolicyStats(len(teacher_models))
    agent_steps = 0
    agent_states = []
    logits_agent_actions = []
    feature_agent_actions = []
    agent_rewards = []
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        batch_start_time = time.time()
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        forward_rng = capture_rng() if args.reward_timing == 'post' else None
        features, logits = model(inputs, is_feat=True)
        trans_student_features = feat_trans(features[-2])
        
        teacher_logits = []
        teacher_features = []
        teacher_embeddings = []
        with torch.no_grad():
            all_teacher_info = []
            for t_model in teacher_models:
                t_features, t_logits = t_model(inputs, is_feat=True)
                t_feature = t_features[-1]
                t_feature = t_feature.detach() 
                t_logits = t_logits.detach() 
                
                teacher_features.append(t_features[-2])
                teacher_logits.append(t_logits)
                teacher_embeddings.append(t_features[-1])
                teacher_info = []
                teacher_info.append(t_feature)
                teacher_info.append(t_logits)
                teacher_info.append(F.cross_entropy(t_logits, targets, reduction='none').unsqueeze(-1)) # 128*1
                teacher_info = torch.cat(teacher_info, dim=1) # teacher logtis , teacher feature , CE_loss , student_teacher_gap
                all_teacher_info.append(teacher_info)

        agent_state = get_agent_state(trans_student_features, teacher_embeddings, logits, teacher_logits, targets, criterion_div)
        
        if args.weight_mode == 'policy':
            agent_states.append(agent_state)
        
        with torch.no_grad():
            logits_actions, feature_actions = agent(agent_state)
        if epoch == 0 or args.weight_mode == 'uniform':
            # Equal weights consistent with the AVER baseline objective:
            # sum_m (1/M) * loss_m instead of sum_m 1.0 * loss_m.
            equal_weight = 1.0 / len(teacher_models)
            logits_actions = torch.full_like(logits_actions, equal_weight)
            feature_actions = torch.full_like(feature_actions, equal_weight)
        logits_actions = logits_actions.detach() # batch_size x teacher_number
        feature_actions = feature_actions.detach()

        if args.weight_mode == 'policy':
            logits_agent_actions.append(logits_actions)
            feature_agent_actions.append(feature_actions)

        if args.rank == 0 and batch_idx % 10 == 0:
            #print('actions:{}'.format(str(actions)))
            args.logger.info('actions:{}'.format(str(logits_actions[0])))
            #args.logger.info('actions:{}'.format(str(logits_actions.max().item())+str(logits_actions.argmax(dim=1))))
        
        loss_cls = criterion_ce(logits, targets)
        
        loss_kd = logits.new_zeros(())
        for idx in range(len(teacher_models)):
            loss_kd = loss_kd + (logits_actions[:, idx] * criterion_div(logits, teacher_logits[idx].detach(), unreduce=True)).mean()
        loss_feat = logits.new_zeros(())
        
        if args.feat_kd == 'mse':
            feat_kd_func = FeatureMSELoss()
        elif args.feat_kd == 'kl':
            feat_kd_func = FeatureKLLoss(args.kd_T)

        for idx in range(len(teacher_models)):
            loss_feat = loss_feat +  (feature_actions[:, idx] * feat_kd_func(trans_student_features[idx], teacher_features[idx])).mean()

        loss_feat = args.feat_weight * loss_feat
        
        loss = args.ce_weight * loss_cls + args.kd_weight * loss_kd + loss_feat
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite student loss')
        loss.backward()
        optimizer.step()

        if args.reward_timing == 'post':
            with reward_forward_context(model, feat_trans, forward_rng=forward_rng):
                reward_features, reward_logits = model(inputs, is_feat=True)
                reward_trans_features = feat_trans(reward_features[-2])
                teacher_rewards = compute_teacher_rewards(
                    args, reward_logits, reward_trans_features, teacher_logits,
                    teacher_features, targets, criterion_div, feat_kd_func)
        else:
            teacher_rewards = compute_teacher_rewards(
                args, logits, trans_student_features, teacher_logits,
                teacher_features, targets, criterion_div, feat_kd_func)
        normalized_reward = normalize_rewards(teacher_rewards)
        if args.weight_mode == 'policy':
            agent_rewards.append(normalized_reward)
        stats.update(logits_actions, feature_actions, teacher_rewards)
        
        
        train_loss.update(loss.item(), inputs.size(0))
        train_loss_cls.update(loss_cls.item(), inputs.size(0))
        train_loss_kd.update(loss_kd.item(), inputs.size(0))
        train_loss_feat.update(loss_feat.item(), inputs.size(0))
        
        top1, top5 = correct_num(logits, targets, topk=(1, 5))
        top1_num += top1
        top5_num += top5
        total += targets.size(0)

        if args.rank == 0 and batch_idx % getattr(args, 'print_freq', 10) == 0:
            print('Epoch:{}, batch_idx:{}/{}, lr:{:.5f}, Duration:{:.2f}, CLS Loss:{:.2f},' 
                'KD Loss:{:.2f}, Feature Loss:{:.2f}, Top-1 Acc:{:.2f}'.format(
                epoch, batch_idx, len(train_loader), lr, time.time()-batch_start_time, 
                train_loss_cls.avg, train_loss_kd.avg, train_loss_feat.avg, 
                (top1_num/total*100.).item()))
        if batch_idx % args.agent_step == 0 and batch_idx != 0 and agent_states:
            agent_steps += train_agent(args, epoch, agent_states, agent_rewards, logits_agent_actions,
                        feature_agent_actions, agent, agent_optimizer)
            agent_states = []
            logits_agent_actions = []
            feature_agent_actions = []
            agent_rewards = []
        
    
    acc1 = top1_num / total
    acc5 = top5_num / total

    if args.rank == 0:
        args.logger.info('Epoch:{}\t lr:{:.4f}\t Duration:{:.3f}'
                    '\n Train_loss:{:.5f}'
                    '\t Train_loss_cls:{:.5f}'
                    '\t Train_loss_kd:{:.5f}'
                    '\t Train_loss_feat:{:.5f}'
                    '\nTrain top-1 accuracy:{:.2f}'
                    .format(epoch, lr, time.time() - start_time,
                            train_loss.avg,
                            train_loss_cls.avg,
                            train_loss_kd.avg,
                            train_loss_feat.avg,
                            acc1*100.))
    if len(agent_states) != 0:
        agent_steps += train_agent(args, epoch, agent_states, agent_rewards, logits_agent_actions,
                    feature_agent_actions, agent, agent_optimizer)
    return write_policy_stats(args, epoch, stats, agent, agent_steps)


def test(epoch, net, device, val_loader, criterion_ce, args, verbose=True):
    test_loss_cls = AverageMeter('Loss', ':.4e')
    top1_num = 0
    top5_num = 0
    total = 0
    
    net.eval()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(val_loader):
            batch_start_time = time.time()
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            features, logits = net(inputs, is_feat=True)
            loss_cls = criterion_ce(logits, targets)

            test_loss_cls.update(loss_cls.item(), inputs.size(0))

            top1, top5 = correct_num(logits, targets, topk=(1, 5))
            top1_num += top1
            top5_num += top5
            total += targets.size(0)
            
            if args.rank == 0 and verbose and batch_idx % getattr(args, 'print_freq', 10) == 0:
                print('Epoch:{}, batch_idx:{}/{}, Duration:{:.2f}, Test Top-1 Acc:{:.4f}'.format(
                    epoch, batch_idx, len(val_loader), time.time()-batch_start_time, (top1_num/(total)*100.).item()))
            
        class_acc1 = round((top1_num/total*100.).item(), 4)
        class_acc5 = round((top5_num/total*100.).item(), 4)

        if args.rank == 0 and verbose:
            args.logger.info('Test epoch:{}\t Test_loss_cls:{:.5f}\nTest top-1 accuracy: {}\nTest top-5 accuracy: {}'
                        .format(epoch, test_loss_cls.avg, str(class_acc1), str(class_acc5)))
    return class_acc1
    
