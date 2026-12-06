# Project 2 — 用 Matplotlib 可视化分类器的预测

姓名：罗梓浩　学号：2025681020

## 1 环境

- Python 3.9 及以上（本机实测 3.14.2）
- 依赖numpy、matplotlib、scikit-learn与Pillow（后者的作用是让matplotlib能写png）：

```bash
python -m pip install -r requirements.txt
```

本机实测版本：numpy 2.5.3、matplotlib 3.11.1、scikit-learn 1.9.0。

## 2 运行方式

把本仓库的 `tasks.py` 与 `extension.py` 放进提供的 `project2-visualization-student` 目录，覆盖同名文件，在该目录下执行：

```bash
python main.py --completed
python extension.py
```

`main.py` 会训练两个分类器、对网格逐点预测，并调用 `tasks.py` 中的四个函数，生成六张必做图；`--completed` 参数的作用是：只要还有必做函数未实现就以非零状态退出，因此返回 0 即表示六个绘图调用全部完成。

`extension.py` 是 Task 4 扩展的入口：它重新准备三维数据、训练二分类模型、建画布，调用 `tasks.py` 中的扩展函数，生成第七张图。

## 3 预期输出

`python main.py --completed`：

```
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
SAVED logistic_regions
SAVED logistic_probabilities
SAVED forest_regions
SAVED forest_probabilities
SAVED boundary_3d
SAVED probability_3d
Unfinished plotting calls: 0
```

`python extension.py`：

```
binary model classes_: [1 2]
SAVED outputs\extension_3d.png
```

执行结束后 `outputs/` 下应有七张图：

```
logistic_regions.png      logistic_probabilities.png
forest_regions.png        forest_probabilities.png
boundary_3d.png           probability_3d.png
extension_3d.png
```

## 4 实现范围

`tasks.py` 中完成四个必做函数与一个扩展函数：

1. `plot_regions`：用`contourf`把网格上的预测类别填成三块颜色，类别分界取-0.5、0.5、1.5、2.5；再用散点叠加真实样本，轴标签带单位；
2. `plot_probabilities`：每个品种一个概率面板，三个面板共用0–1的`vmin`/`vmax`与同一组`levels`，并共用一条色标；
3. `plot_boundary_3d`：由`w·x + b = 0`解出z，画出`P(virginica)=0.5`的平面，超出坐标盒的部分用掩码去掉；叠加100朵观测花；
4. `plot_probability_3d`：在三个特征范围内取15×15×15的探测点，按virginica的概率上色，色标固定0–1；
5. `plot_boundary_and_probability_3d`（扩展）：把上面的平面与概率点云画进同一个三维坐标系，用一条独立色标，便于对照“决策边界即概率0.5的等值面”。

`extension.py` 只负责准备数据、建画布、调用扩展函数并保存图片，不含绘图逻辑。

其余文件（`main.py`、`README.md`、`requirements.txt`、`data/`、`task-sources/`）由课程提供，未作修改。

## 5 图表说明

- `logistic_regions.png` / `forest_regions.png`：横轴花瓣长度、纵轴花瓣宽度（cm），背景色块是模型判断，圆点是真实品种；
- `logistic_probabilities.png` / `forest_probabilities.png`：三个面板分别是setosa、versicolor、virginica的概率，共用0–1色标；
- `boundary_3d.png`：三个轴依次为花萼宽度、花瓣长度、花瓣宽度（cm），灰色平面是二分类模型的0.5分界；
- `probability_3d.png`：同一模型的三维概率场，紫色接近0、黄色接近1；
- `extension_3d.png`：平面与概率点云叠加，平面所在处颜色约为0.5，用于验证两张图描述的是同一个模型。

## 6 说明

- `data/learning_states.npz`与`learning_history.csv`属于课程材料，本仓库不重复提交，运行时使用课程提供的版本；
- 二维部分只用训练集拟合标准化器，验证集与绘图网格复用同一个标准化器；
- 三维部分的二分类模型在原始单位下拟合，未做标准化，因此平面方程可直接由`model.coef_`与`model.intercept_`得到；
- 全部绘图仅使用 Matplotlib，未使用其他可视化库。
