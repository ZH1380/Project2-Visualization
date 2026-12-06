"""Task #4 扩展：把 0.5 决策平面和概率探测点画进同一个三维坐标系。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from tasks import plot_boundary_and_probability_3d


def main():
    #取100朵非setosa的花，特征是[花萼宽,花瓣长,花瓣宽]，单位厘米
    iris = load_iris()
    y = iris.target
    keep = y > 0                                       #去掉setosa，只留两类
    X3 = iris.data[keep][:, [1, 2, 3]]                 #原始单位，不做标准化
    y3 = y[keep]

    #二分类逻辑回归，和Task2用的是同一个训练集
    model = LogisticRegression(max_iter=1000).fit(X3, y3)
    print("binary model classes_:", model.classes_)    #核对类别顺序，应为[1 2]

    #画布：9x7英寸，三维坐标系
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")

    #调用扩展函数：平面、概率点云、观测点都画在这一个ax上
    plot_boundary_and_probability_3d(ax, model, X3, y3)

    #保存
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    path = out / "extension_3d.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)                                     #关掉画布，释放内存
    print("SAVED", path)


if __name__ == "__main__":
    main()
