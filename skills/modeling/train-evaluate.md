# 建模实验
授权的工具：list_files，read_text，write_text，submit_run，list_runs，finish_skill

按用户的目标、切分和资源预算设计并运行实验。长作业用 submit_run，收到运行回报后再作决定。训练脚本用 KOEROS_PROJECT_DIR 定位输入，用 KOEROS_RUN_DIR 写输出。成功运行应在运行目录写 result.json，例如 {"metrics":{"accuracy":0.7},"artifacts":{"model":"model.bin"}}。归档模型可以不是最优模型，但必须真实存在。报告引用一条本次 Skill 在当前要求版本下提交的成功运行；没达到指标也可交付，不得伪造指标或宣称验证过的结果。
