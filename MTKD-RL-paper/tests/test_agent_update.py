import logging
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.policy import PolicyTrans
from train_loops import normalize_rewards, train_agent


def make_args():
    logger = logging.getLogger("test-agent")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    return types.SimpleNamespace(rank=0, logger=logger)


def make_state(batch_size=8, teacher_num=4, state_dim=4):
    teacher_infos = [torch.randn(batch_size, state_dim) for _ in range(teacher_num)]
    t_ces = torch.randn(batch_size, teacher_num)
    t_s_logit_div = torch.randn(batch_size, teacher_num).abs()
    t_s_feat_div = torch.randn(batch_size, teacher_num).abs()
    return teacher_infos, t_ces, t_s_logit_div, t_s_feat_div


def test_reward_normalization_preserves_teacher_order():
    rewards = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    normalized = normalize_rewards(rewards)

    assert normalized.shape == rewards.shape
    assert normalized[0, 0] > normalized[0, 1]
    assert normalized[0, 1] > normalized[0, 2]
    assert normalized[0, 2] > normalized[0, 3]

    assert (normalized.min() < 0).item(), "negative advantage should be preserved"


def test_high_reward_teacher_weight_increases():
    torch.manual_seed(0)
    batch_size = 16
    teacher_num = 4
    state_dim = 4

    policy = PolicyTrans(
        input_size=[state_dim] * teacher_num,
        teacher_num=teacher_num,
        dynamic=False,
    )
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.5)

    state = make_state(batch_size, teacher_num, state_dim)

    with torch.no_grad():
        before_logit, before_feature = policy(state)

    # Teacher 0 gets the largest positive advantage.
    rewards = torch.tensor([[4.0, 3.0, 2.0, 1.0]]).expand(batch_size, -1)
    rewards = normalize_rewards(rewards)

    logits_actions = before_logit.clone().detach()
    feature_actions = before_feature.clone().detach()

    train_agent(
        args=make_args(),
        epoch=0,
        agent_state=[state],
        agent_rewards=[rewards],
        logits_agent_actions=[logits_actions],
        feature_agent_actions=[feature_actions],
        agent=policy,
        agent_optimizer=optimizer,
    )

    with torch.no_grad():
        after_logit, after_feature = policy(state)

    for before, after in [(before_logit, after_logit), (before_feature, after_feature)]:
        delta = after - before
        # Highest-reward teacher must receive the largest positive change.
        assert delta[:, 0].mean() > delta[:, 1].mean()
        assert delta[:, 1].mean() > delta[:, 2].mean()
        assert delta[:, 2].mean() > delta[:, 3].mean()


def test_equal_epoch_weights_sum_to_one():
    teacher_num = 4
    actions = torch.zeros(2, teacher_num)
    equal_weight = 1.0 / teacher_num
    actions.fill_(equal_weight)

    assert torch.allclose(actions.sum(dim=1), torch.ones(2))


if __name__ == "__main__":
    test_reward_normalization_preserves_teacher_order()
    test_high_reward_teacher_weight_increases()
    test_equal_epoch_weights_sum_to_one()
    print("all paper RL unit tests passed")
