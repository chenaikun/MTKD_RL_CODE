**代码修改核对附件，2026-12-04**

以下为本地文件的只读比较，patch仅供阅读，没有执行应用，也没有改动训练代码。

原版可读副本使用 `MTKD-RL-annotated`；本地 `MTKD-RL` 为空。下载的云端 A/B 源码快照与该副本相比，Python文件仅 `setting.py` 不同。

`01`表示原版→v1，`02`表示v1→v2；`added`为新增，`modified`为修改。文件链接指向当前版本，可打开patch看具体删除和增加的行。

| 对照 | 状态 | 文件 |
|---|---|---|
| 01_original_to_v1 | added | [tests/test_agent_update.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/tests/test_agent_update.py:1) |
| 01_original_to_v1 | modified | [train_loops.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_loops.py:1) |
| 01_original_to_v1 | modified | [train_student_rl.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_student_rl.py:1) |
| 02_v1_to_v2 | modified | [dataset/cifar100.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/dataset/cifar100.py:1) |
| 02_v1_to_v2 | modified | [models/util.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/models/util.py:1) |
| 02_v1_to_v2 | added | [rl_runtime.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/rl_runtime.py:1) |
| 02_v1_to_v2 | added | [scripts/inspect_run.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/scripts/inspect_run.py:1) |
| 02_v1_to_v2 | added | [scripts/run_autodl.sh](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/scripts/run_autodl.sh:1) |
| 02_v1_to_v2 | modified | [tests/test_agent_update.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/tests/test_agent_update.py:1) |
| 02_v1_to_v2 | added | [tests/test_v2.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/tests/test_v2.py:1) |
| 02_v1_to_v2 | modified | [train_loops.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_loops.py:1) |
| 02_v1_to_v2 | modified | [train_student_rl.py](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_student_rl.py:1) |

**原始diff附件**

- [01_original_to_v1.patch](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD_CODE_REVIEW_2026-12-04/01_original_to_v1.patch)
- [02_v1_to_v2.patch](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD_CODE_REVIEW_2026-12-04/02_v1_to_v2.patch)

[本次核对的源码哈希清单](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD_CODE_REVIEW_2026-12-04/SOURCE_SHA256.json)

清单包含Python源码、测试和shell启动脚本；没有变化的骨干和策略文件不会列入diff。说明文档的用途见主汇报稿。本哈希清单标识当前本地副本，不能替代对云端实际运行文件的核验。
