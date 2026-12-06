"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    n = int(np.max(region)) + 1                    #类别数：鸢尾花是3类
    levels = np.arange(-0.5, n + 0.5, 1)           #把整数类别0/1/2切成三档
    fill = ["#f6c9c9", "#c3d9f2", "#c9e8c9"][:n]   #区域填充：浅
    dot = ["#c0392b", "#2e6db4", "#2f8f46"]        #散点颜色：深，和底色区分
    names = ["setosa", "versicolor", "virginica"]

    ax.contourf(xx, yy, region, levels=levels, colors=fill, alpha=0.55)         #contourf按levels把每个格点归到某一档再填色

    for i in range(n):
        mask = y == i                              #挑出第i类的样本
        ax.scatter(X[mask, 0], X[mask, 1], s=26, c=dot[i], edgecolors="white", linewidths=0.6, label=names[i], zorder=3)       #zorder保证点画在区域上面

    #坐标轴
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())

    ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.9)       #图例


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    axes = np.ravel(axes)                          #传入数据整合成一维
    levels = np.linspace(0, 1, 11)                 #0,0.1,...,1.0，共11个边界
    mappable = None

    for i, ax in enumerate(axes):
        p = probabilities[..., i]                  #取第i类的概率图，形状(120,160)
        mappable = ax.contourf(xx, yy, p, levels=levels, cmap="viridis", vmin=0, vmax=1)   #vmin/vmax锁死刻度
        ax.set_title(str(class_names[i]))          #标题用品种名，顺序同classes_
        ax.set_xlabel("Petal length (cm)")
        if i == 0:
            ax.set_ylabel("Petal width (cm)")      #只给第一个面板纵轴，避免重复
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())

    #三个面板共用一条色标，放在最右边
    fig = axes[0].figure
    cbar = fig.colorbar(mappable, ax=list(axes), shrink=0.85, pad=0.02)
    cbar.set_label("P(class)")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    w = model.coef_[0]                             #三个特征各自的权重
    b = model.intercept_[0]                        #偏置

    colors = {1: "#2e6db4", 2: "#2f8f46"}          #标签是1和2，0(setosa)已被滤掉
    names = {1: "versicolor", 2: "virginica"}

    #100朵观测到的花
    for k in (1, 2):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=26, c=colors[k], edgecolors="white", linewidths=0.5, label=names[k], depthshade=False)

    #解平面：w0*x+w1*y+w2*z+b=0，移项得z=-(w0*x+w1*y+b)/w2
    x0, x1 = X[:, 0].min(), X[:, 0].max()
    y0, y1 = X[:, 1].min(), X[:, 1].max()
    z0, z1 = X[:, 2].min(), X[:, 2].max()

    gx, gy = np.meshgrid(np.linspace(x0, x1, 40), np.linspace(y0, y1, 40))
    gz = -(w[0] * gx + w[1] * gy + b) / w[2]
    gz = np.ma.masked_outside(gz, z0, z1)          #盒子外的部分不画，否则平面会伸出去

    ax.plot_surface(gx, gy, gz, color="#888888", alpha=0.35, linewidth=0, antialiased=True)

    #坐标轴与范围
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)

    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=18, azim=-60)                #调视角


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    #在三个特征的空间里撒探测点，按P(virginica)上色
    x0, x1 = X[:, 0].min(), X[:, 0].max()
    y0, y1 = X[:, 1].min(), X[:, 1].max()
    z0, z1 = X[:, 2].min(), X[:, 2].max()

    #建立三维探测网格（15x15x15）
    g = 15
    gx, gy, gz = np.meshgrid(np.linspace(x0, x1, g), np.linspace(y0, y1, g), np.linspace(z0, z1, g))
    pts = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]   #拼成(3375,3)

    p = model.predict_proba(pts)[:, 1]      #预测概率的第1列为virginica

    mappable = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=p, cmap="viridis", vmin=0, vmax=1, s=7, alpha=0.55, linewidths=0, depthshade=False)        #按概率上色，vmin/vmax固定0和1

    for k, c, nm in ((1, "#2e6db4", "versicolor"), (2, "#2f8f46", "virginica")):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=26, c=c, edgecolors="white", linewidths=0.5, label=nm, depthshade=False)            #真实点与探测点做区分

    #色标与坐标轴
    cb = ax.figure.colorbar(mappable, ax=ax, shrink=0.65, pad=0.08)
    cb.set_label("P(virginica)")
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)

    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=20, azim=-55)


# Task #4, slides 54–57 — extension: boundary plane + probability probes in one view
def plot_boundary_and_probability_3d(ax, model, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    #把Task2的0.5平面和Task3的概率点云画进同一个坐标系，看两者是否重合
    w = model.coef_[0]                             #三个特征各自的权重
    b = model.intercept_[0]                        #偏置

    x0, x1 = X[:, 0].min(), X[:, 0].max()
    y0, y1 = X[:, 1].min(), X[:, 1].max()
    z0, z1 = X[:, 2].min(), X[:, 2].max()

    #概率探测点云（13x13x13）
    g = 11
    gx, gy, gz = np.meshgrid(np.linspace(x0, x1, g), np.linspace(y0, y1, g), np.linspace(z0, z1, g))
    pts = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]
    p = model.predict_proba(pts)[:, 1]             #第1列为virginica
    mappable = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=p, cmap="viridis", vmin=0, vmax=1, s=7, alpha=0.55, linewidths=0, depthshade=False)

    #0.5平面
    px, py = np.meshgrid(np.linspace(x0, x1, 80), np.linspace(y0, y1, 80))
    pz = -(w[0] * px + w[1] * py + b) / w[2]
    pz = np.ma.masked_outside(pz, z0, z1)          #盒子外的部分不画
    ax.plot_surface(px, py, pz, color="#333333", alpha=0.30, linewidth=0, antialiased=True)

    #观测点
    colors = {1: "#2e6db4", 2: "#2f8f46"}          #标签是1和2，0(setosa)已过滤
    names = {1: "versicolor", 2: "virginica"}
    for k in (1, 2):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=24, c=colors[k], edgecolors="white", linewidths=0.5, label=names[k], depthshade=False)

    #色标与坐标轴
    cb = ax.figure.colorbar(mappable, ax=ax, shrink=0.62, pad=0.08)
    cb.set_label("P(virginica)")
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)

    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=20, azim=-55)
