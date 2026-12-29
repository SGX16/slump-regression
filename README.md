# 混凝土坍落度预测

从配合比、温度、运输距离和材料实际用量预测实验室测得的坍落度。原项目中我参与样本标注和训练，这里整理了表格回归部分。

[主程序](table_slump_predict.py) 从 `materials` 的 JSON 数组中提取实际用量相对设计值的偏差、材料利用率和单位体积用量，经过缺失值处理和类别编码后，分别训练四类树模型。

## 用合成数据跑通流程

```sh
python -m pip install -r requirements.txt
python make_demo.py
python table_slump_predict.py train --data-dir demo --output-dir results
python table_slump_predict.py predict --group 45D150 --input demo/45D150test.csv --model-dir results --output results/pred.csv
```

[数据生成器](make_demo.py) 给出了四组 CSV 的格式。`mixdecription` 沿用原字段拼写，`lab_slump` 为目标列。预测时只加载自己训练或可信来源的 joblib 文件。

## 总体误差会掩盖什么？

原实验在 4 组共 93 条测试记录上得到以下按样本数加权的平均绝对误差。示例数据仅用于检查输入输出，无法复现这些数值。

| 模型 | MAE（毫米） |
| --- | ---: |
| 随机森林 | 18.86 |
| 直方图梯度提升 | 18.93 |
| 梯度提升 | 19.73 |
| 极端随机树 | 19.90 |

随机森林总体最低，但在只有 11 个样本的 45D175 组上误差为 36.85 毫米，超过按训练集中位数预测的 30.91 毫米。可在 `model_comparison.csv` 中按组检查。原流程根据测试误差保存模型，正式评估前应另设验证集选模，再用独立测试集评估。
