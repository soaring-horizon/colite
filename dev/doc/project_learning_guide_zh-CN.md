# Colite 项目系统学习与面试指南

> 阅读基线：2026-11-08 当前工作树；Git 基线 `c44c3a7`，版本文件为 `0.1.0-rc3`。当前工作树包含尚未提交的算法、CLI 与 GUI 改动，本文反映阅读时的代码，不等同于该提交或已封存发布包的能力。
>
> 本文依据仓库源码、接口、测试和项目记录整理。文中的算法公式用于解释实现原理，伪代码不代表逐行实现；历史性能数据明确标注出处，不是本次重新运行的结果。个人贡献不能由代码仓库推断，面试表达应替换为自己的真实工作。

## 阅读导航

1. [项目定位与能力边界](#s01)
2. [架构、目录与依赖](#s02)
3. [核心数据结构与坐标约定](#s03)
4. [从一次命令追踪完整数据流](#s04)
5. [图像、相机与特征提取](#s05)
6. [候选配对、描述子匹配与几何验证](#s06)
7. [增量 SfM：初始化、注册与三角化](#s07)
8. [Bundle Adjustment 深入理解](#s08)
9. [多模型、全局与层次重建](#s09)
10. [MVS：去畸变、PatchMatch 与 Fusion](#s10)
11. [表面重建、简化与纹理](#s11)
12. [文件格式、缓存与断点恢复](#s12)
13. [并行、CUDA 与内存优化](#s13)
14. [Qt 桌面工作台](#s14)
15. [构建、运行与测试实践](#s15)
16. [效果评估与性能证据](#s16)
17. [故障诊断与设计复盘](#s17)
18. [面试介绍与项目亮点](#s18)
19. [面试问答与追问](#s19)
20. [学习路线与动手练习](#s20)
21. [源码阅读索引与术语速查](#s21)

<a id="s01"></a>
## 1. 项目定位与能力边界

### 1.1 一句话理解项目

Colite 是一个使用 C++17 实现的 SfM + MVS 三维重建系统：输入多张有重叠区域的照片，估计相机与稀疏结构，再生成稠密点云、表面网格和纹理模型，并通过 CLI 和 Qt 原生工作台提供操作入口。

| 阶段 | 已知输入 | 主要未知量 | 输出 |
|---|---|---|---|
| SfM（Structure from Motion） | 图像、可选内参/位置先验 | 相机位姿、内参、稀疏三维点 | 注册相机和稀疏模型 |
| MVS（Multi-View Stereo） | 图像、相机模型及位姿 | 像素深度、法线、稠密表面 | 深度图、法线图、融合点云 |
| Surface | 点云、法线或可见性 | 表面连接关系、简化网格、UV | PLY 网格、纹理图集 |
| Desktop | 项目与参数、CLI 能力 | 任务状态与产物有效性 | 可操作、可检查的重建工作台 |

SfM 的核心困难是“相机与结构都未知”；MVS 的核心困难是“相机已知，但弱纹理、遮挡、反光等区域难以可靠匹配”。后端 MVS 无法普遍修复上游错误位姿。

### 1.2 当前能力应如何表述

- 已存在完整经典链路：SIFT、匹配、E/F/H 验证、增量注册、三角化、局部/全局 BA、PatchMatch、Fusion、网格与纹理。
- SIFT、描述子匹配、PatchMatch 有可选 CUDA 路径；BA 使用 Ceres 的 CPU 求解配置，不能概括成“整条流水线全部 GPU 化”。
- 可选 ONNX Runtime 接入 ALIKED N16Rot/N32 和 LightGlue；是否能运行取决于构建、模型文件及 execution provider。
- 稀疏模型支持 COLMAP TXT/BIN；MVS 支持多种标准交换产物。内部 SfM 存储仍为文件 workspace，不是 COLMAP SQLite 数据库。
- 全局和层次 SfM 已有实现，但不能据此宣称所有大规模或退化场景都充分验证。
- Qt 工作台通过原生 CLI 运行重建，具有参数配置、照片/特征/匹配检查、三维结果显示和任务管理。

**需要特别区分的入口差异：**当前独立 `mapper --Colite.mapper` 只接受 `incremental|global`；`recon_sfm --Colite.mapper` 接受 `incremental|global|hierarchical`。不能把组合入口的能力直接套用到独立命令。见 [mapper 解析器](../../src/colite/exe/mapper.cpp) 和 [recon_sfm 解析器](../../src/colite/exe/recon_sfm.cpp)。

### 1.3 与 COLMAP 的关系

COLMAP 是参数语义、格式交换、行为对齐和 A/B 测试的主要参考。兼容需要拆成四层理解：

1. **格式兼容**：文件能否正确读写、字段是否完整。
2. **参数兼容**：名称、单位、默认值与适用场景是否一致。
3. **算法行为接近**：采样、退化判定、优化调度是否接近。
4. **结果质量接近**：在指定数据上是否有相近覆盖、误差与性能。

第一层成立不代表后三层全部成立。项目也使用 Eigen、Ceres、PoissonRecon、可选 CGAL/PoseLib 等组件，准确的介绍应说明自有实现、集成组件与参考来源。

<a id="s02"></a>
## 2. 架构、目录与依赖

### 2.1 系统全景

```mermaid
flowchart TD
    GUI[Qt 工作台] --> CLI[统一 CLI / exe]
    CLI --> CTRL[controllers 阶段编排]
    CTRL --> FEAT[features 特征]
    CTRL --> MATCH[matching 匹配与验证]
    CTRL --> SFM[sfm 稀疏重建]
    CTRL --> MVS[mvs 稠密与表面]
    FEAT --> CORE[core 数据结构与几何]
    MATCH --> CORE
    SFM --> CORE
    MVS --> CORE
    CTRL --> IO[io 文件与模型]
    IO --> CORE
    CLI --> STAGE[stage manifest / recon_auto]
```

这是职责分层图，不表示每个目录都编译成独立库。当前 CMake 将大量模块组成 `colite_core`，CLI 和 GUI 有各自目标。源码目录的逻辑边界与链接目标边界要分别理解。

| 目录 | 核心职责 | 学习时应回答的问题 |
|---|---|---|
| `include/colite/core`、`src/colite/core` | Camera、Pose、Image、Point、Reconstruction、并行 | 坐标是什么？谁拥有状态？ |
| `features` | SIFT、ALIKED、遮罩、ONNX 运行时 | 不同后端如何产生同一特征契约？ |
| `matching` | 配对、描述子搜索、guided matching、几何验证 | 相似外观如何变成可信几何边？ |
| `sfm` | 初始化、注册、三角化、BA、模型合并 | 模型怎样增长、纠错和收敛？ |
| `mvs` | 去畸变、深度/法线、Fusion、网格、纹理 | 稀疏几何怎样变为连续表面？ |
| `io` | workspace、模型、图像元数据和资源 | 如何保存、恢复和交换结果？ |
| `controllers` | 单阶段或组合算法调度 | 生命周期、线程、缓存在哪里管理？ |
| `exe` | 参数解析、命令分派、阶段计划 | 怎样把用户配置交给算法？ |
| `gui` | 原生工作台、参数、任务、可视化 | 如何保持交互响应和状态可信？ |
| `dev/test`、`dev/test/gui` | 核心、集成、脚本与 UI 回归 | 什么证据证明语义没有被破坏？ |
| `scripts` | 基准、评估、交换、打包 | 如何复现和交付？ |
| `thirdparty` | 随仓库构建的第三方代码 | 哪些能力来自集成？ |

### 2.2 主要依赖及其作用

| 依赖 | 作用 | 边界 |
|---|---|---|
| Eigen 3.4+ | 向量、矩阵、四元数、几何计算 | 对齐与编译选项会影响 ABI |
| OpenCV `core/imgcodecs/imgproc` | 图像容器、解码、缩放与采样等 | 当前核心几何不依赖 `calib3d`，SIFT 不直接调用 `cv::SIFT` |
| Ceres | 非线性最小二乘、位姿/结构/内参优化 | 求解器不替代残差和约束设计 |
| glog | 分级日志 | 性能日志与结果摘要各有用途 |
| FLANN | 描述子近似近邻搜索 | 与精确暴力匹配是不同后端 |
| CUDA / cuBLAS | SIFT、匹配与 PatchMatch 加速 | 编译可用不等于设备运行可用 |
| PoseLib（可选） | 两视图最小求解器等 | 缺失会改变 E/F 求解路径 |
| 仓库内 P3P / EPnP | 图像注册的绝对位姿估计 | 外部 PoseLib 缺失时仍有相应内置路径 |
| PoissonRecon | Poisson 表面重建 | 随仓库构建，不是运行时下载工具 |
| CGAL（可选） | 三维 Delaunay 四面体剖分 | Delaunay 能力取决于构建 |
| ONNX Runtime（可选） | 学习特征与匹配推理 | 模型、设备、张量语义需匹配 |
| Qt 5.15.2 EXACT（可选） | Widgets、OpenGL 显示、进程与异步任务 | 独立 GUI 构建不需要链接整套算法依赖 |

依据：[根 CMake](../../CMakeLists.txt)、[核心目标 CMake](../../src/colite/CMakeLists.txt)、[GUI CMake](../../gui/CMakeLists.txt)。项目还用[依赖边界测试](../test/integration/sfm_dependency_boundary_test.cpp)约束“几何不回退到 OpenCV 黑盒”和“CLI 不复制控制器流程”。

<a id="s03"></a>
## 3. 核心数据结构与坐标约定

### 3.1 重建状态的对象关系

```text
Reconstruction
  ├─ cameras: CameraId → Camera（尺寸、模型、内参）
  ├─ images:  ImageId → Image（名称、CameraId、Pose、Point2D）
  ├─ points:  Point3DId → Point3D（XYZ、颜色、误差、Track）
  └─ registered_image_ids

Image.points2d[index].point3d_id  ←→  Point3D.track 中的 (ImageId, index)

MatchGraph（中间状态，独立于最终 Reconstruction）
  ├─ features: ImageId → FeatureSet
  ├─ matches: 有序 ImagePair → 原始 FeatureMatch 列表
  └─ verified_geometries: 有序 ImagePair → TwoViewGeometry
```

`Camera` 与 `Image` 不是一一对应：同一相机、同一焦距和分辨率下的多张图片可以共享内参。`registered` 表示位姿已纳入模型，不代表每个像素或特征都已经三角化。

**最重要的不变量：**二维观测关联的三维点，与三维点 Track 中记录的观测必须双向一致。删除观测、合并点、过滤短轨迹时，不能只改一侧。

另有两个有用的工程设计：

- `NextPoint3DId()` 单调推进，导入和删除也不回收旧 ID；局部更新可用“新增点 ID 边界”避免复制全部点集合。
- `BeginPoint3DChangeTracking()` / `EndPoint3DChangeTracking()` 收集变化点，`Point3DChangeVersion()` 为同步更新缓存提供失效依据；BA 的直接参数写入不属于该观测修改跟踪范围。

入口：[reconstruction.h](../../include/colite/core/reconstruction.h)、[reconstruction.cpp](../../src/colite/core/reconstruction.cpp)、[observation_manager.cpp](../../src/colite/sfm/observation_manager.cpp)。

### 3.2 位姿方向和相机中心

`Pose3` 使用 world → camera：

$$X_c = R_{cw}X_w+t_{cw},\qquad C_w=-R_{cw}^{T}t_{cw}.$$

因此，`t_cw` **不是**世界坐标下的相机位置。两个 Pose 的乘法表示变换复合；求逆时旋转取逆，平移为逆旋转作用下的负平移。

针孔投影可写为：

$$u=f_xX_c/Z_c+c_x,\qquad v=f_yY_c/Z_c+c_y.$$

带畸变模型需要先在归一化平面应用各自畸变函数。反投影通常得到射线，单个像素本身不提供距离；MVS depth 与归一化方向结合才能恢复三维坐标。

需要检查的约定：

- COLMAP 像素左上中心是 `(0.5, 0.5)`，OpenCV 通常按 `(0, 0)` 表达像素中心，接口转换必须显式处理。
- Eigen 四元数系数内存顺序为 `x,y,z,w`；COLMAP 模型记录常用 `qw,qx,qy,qz`，序列化不能直接复制内存。
- 法线有参考相机坐标与世界坐标之分；跨视图比较要先统一坐标。
- 无绝对尺度约束的单目重建只有相似变换意义，不能直接把坐标单位当成米。

入口：[pose.h](../../include/colite/core/pose.h)、[camera.h](../../include/colite/core/camera.h)、[camera.cpp](../../src/colite/core/camera.cpp)。当前枚举包含 12 种相机模型；读源码时不要只相信仍写着“第一版”的旧注释。

### 3.3 特征数据契约

`FeatureSet` 不仅有关键点和描述子，还明确保存 extractor、scalar type、metric、normalization。描述子矩阵为行主序 `float`，每行对应一个关键点。

这样设计是为了防止将 SIFT 的量化角距离阈值直接用于学习描述子。两种特征即使同为浮点数组、维度相同，也不必具有相同的距离分布和阈值语义。

`DescriptorSource` 支持按行延迟读取：Mapper 大多只使用关键点与 verified 匹配，只有特定补全操作才需要部分描述子。接口必须保持请求顺序，包括重复行索引；底层特征文件在对象存活期内应保持不变。

入口：[feature.h](../../include/colite/core/feature.h)、[sfm_workspace.h](../../include/colite/io/sfm_workspace.h)。

### 3.4 有序图像对不是简单交换 ID

`ImagePair::Ordered(a,b)` 将键规范化。若输入方向相反，需要同时：

1. 交换匹配中的 `idx1/idx2`；
2. 转置 E/F；
3. 对 H 取逆；
4. 对相对位姿取逆。

遗漏其中一步会造成“图中存在边，但后续投影错误”。相关实现集中在 [match_graph.cpp](../../src/colite/core/match_graph.cpp)。

<a id="s04"></a>
## 4. 从一次命令追踪完整数据流

### 4.1 命令入口与业务边界

```text
colite_main.cpp
  → RunColite() / command.cpp
    → RunReconSfm()：解析、校验、映射参数
      → ReconSfmController::Run()
        → 相机准备 / 特征 / 配对匹配 / 几何
        → incremental、global 或 hierarchical
        → 着色、摘要、模型输出、缓存记录
```

`recon_auto` 负责组合现有阶段。`recon_mvs` 将稀疏模型和原图接入稠密流程。算法内核不应关心用户采用哪个命令入口。

### 4.2 SfM 的完整信息流

```text
文件名、EXIF、图像尺寸
  → Camera 与 Image schema
  → FeatureSet
  → 候选图像对
  → raw matches
  → E/F/H 验证后的图
  → 初始相机对与初始点
  → PnP 注册新相机
  → 继续轨迹 / 创建点 / 补全 / 合并
  → 局部 BA 与过滤
  → 按增长触发全局精化
  → 注册停滞后的恢复尝试及最终精化
  → RGB 稀疏模型、多个子模型与摘要
```

raw 匹配、verified 内点、Point3D Track 是三个不同层次：

- raw 是外观搜索结果；
- verified 是图像对级别的几何支持；
- Track 是被全局重建接受的跨图像观测关系。

因此 raw 数量多不保证 verified 多，verified 多也不保证能形成长轨迹。

### 4.3 从稀疏到纹理

```text
原图 + 稀疏相机/位姿/点
  → 去畸变针孔 workspace
  → 选择 source views
  → photometric PatchMatch
  → geometric refinement / filtering
  → 深度图、法线图与一致性信息
  → Stereo Fusion → RGB + normal + visibility 点云
  → Poisson 或 Delaunay
  → QEM 简化
  → 标定图像投影与纹理图集
```

去畸变是 MVS 的输入转换，不是增量 SfM 求解本身。独立 `stereo_fusion` 消费已有 maps，不应隐式重跑 PatchMatch。

<a id="s05"></a>
## 5. 图像、相机与特征提取

### 5.1 图像读取和相机共享

图像枚举保留相对路径，避免不同子目录同名文件冲突。EXIF 可提供相机品牌、型号、焦距与定位信息。自动内参共享根据相机身份、焦距标识和尺寸分组；元数据不足时不随意猜测共享。

共享策略的取舍：

| 策略 | 收益 | 可能的问题 |
|---|---|---|
| Single | 参数少、约束集中 | 不同焦距/不同设备被强行共享 |
| Per-image | 灵活 | 自由度增加，弱几何下易过拟合 |
| Per-folder | 便于按采集设备分组 | 目录组织不代表真实内参一致 |
| Auto | 利用元数据减少手动配置 | 依赖元数据完整性 |

缺乏可靠焦距时使用默认焦距因子初始化，不等于完成相机标定。GPS 可转换为局部 ENU，是否进入对齐或 BA 由显式配置决定。

入口：[sfm_camera_setup.cpp](../../src/colite/controllers/sfm_camera_setup.cpp)、[image_reader.cpp](../../src/colite/io/image_reader.cpp)、[camera_prior.cpp](../../src/colite/io/camera_prior.cpp)。

### 5.2 SIFT 原理与本项目后端

SIFT 的学习顺序：高斯金字塔 → DoG 极值 → 亚像素定位 → 低对比度/边缘过滤 → 主方向 → 局部梯度直方图描述子。

经典 SIFT 的 4×4 空间单元、每单元 8 个方向构成 128 维描述子。尺度和方向归一化提高跨缩放、旋转的重复性，但并不保证任意视角或光照变化下稳定。

RootSIFT 对非负描述子先做 L1 归一化，再逐元素开平方：

$$\hat d_i=\sqrt{d_i/(\sum_jd_j+\epsilon)}.$$

它改变了距离空间，所以比较后端时必须固定归一化方式。SIFT 文件交换还涉及 COLMAP 量化表示与内部浮点表示，不能直接比较未经换算的阈值。

当前 `SiftBackend` 包括 `kVlSift`、`kCvSift`、`kCudaSift`、`kCudaVlSift`、`kAuto`。它们是仓库内接入的实现；`cvsift` 不是直接调用 `cv::SIFT::create()`。`auto` 优先选择可用 CUDA VLFeat 语义路径，否则使用 CPU VLFeat 路径。

**特征上限不是所有后端都严格相同：**VLFeat 语义保留完整尺度层和方向，实际 descriptor 行数可能超过目标预算；OpenCV 语义按响应保留固定预算。比较“都设置 8192”的速度时仍需记录实际行数。

入口：[sift_extractor.h](../../include/colite/features/sift_extractor.h)、[sift_extractor.cpp](../../src/colite/features/sift_extractor.cpp)、[CPU/CUDA 重叠测试](../test/features/sift_cpu_cuda_overlap_test.cpp)。

### 5.3 遮罩与 EXIF 朝向

遮罩过滤必须同步删掉关键点、描述子及外部 shape 行，否则索引立刻错位。遮罩按原始编码图像坐标采样，若图像读取应用了 EXIF 朝向，采样前要映回原坐标。

项目不通过任意缩放遮罩来掩盖尺寸错误，也不在过滤后自动补足特征预算。遮罩内容进入特征身份，继而使匹配与重建失效。

入口：[feature_mask.cpp](../../src/colite/features/feature_mask.cpp)、[feature_mask_test.cpp](../test/features/feature_mask_test.cpp)。

### 5.4 ALIKED 与 LightGlue

ALIKED 负责特征提取，LightGlue 负责学习型匹配，两者不能混为同一个网络。项目也支持 SIFT 与其对应 LightGlue 模型组合。

工程重点包括：模型文件身份、输入名与 shape 校验、坐标变换、descriptor 类型与 normalization、CPU/CUDA provider、推理线程预算和 session 生命周期。

`ScopedAlikedThreadCache` / `ScopedLightGlueThreadCache` 在工作批次结束时释放线程推理缓存。项目记录了 Windows 工作线程退出时 ONNX session TLS 析构阻塞问题，因此不能仅以“使用 thread_local 就自动安全回收”解释生命周期。

入口：[aliked_extractor.cpp](../../src/colite/features/aliked_extractor.cpp)、[learned_matcher.cpp](../../src/colite/matching/learned_matcher.cpp)、[onnx_runtime.cpp](../../src/colite/features/onnx_runtime.cpp)、[官方模型回归](../test/features/official_onnx_golden_test.cpp)。

<a id="s06"></a>
## 6. 候选配对、描述子匹配与几何验证

### 6.1 为什么先选图像对

N 张图像全配对有 `N(N-1)/2` 对；若每张约 K 个 D 维特征，朴素精确匹配的量级为 `O(N²K²D)`。减少无价值的图像对往往比只优化单次距离计算更有效。

| 策略 | 思路 | 适用与限制 |
|---|---|---|
| Exhaustive | 全部图像两两匹配 | 小数据全面；规模增长快 |
| Sequential | 邻近序列、可选扩展间隔 | 视频/连续采集；远距离闭环可能缺失 |
| Spatial | 按位置先验找邻居 | 有可靠位置；空间接近不保证视线重叠 |
| Vocabulary tree | 视觉词检索候选 | 无序大集合；检索遗漏会丢掉几何边 |
| Transitive | 从 verified 路径生成新 pair | 补图连通；仍需真实匹配与几何验证 |

入口：[pair_generator.cpp](../../src/colite/matching/pair_generator.cpp)、[vocabulary_tree.cpp](../../src/colite/matching/vocabulary_tree.cpp)。自建词树不应被描述为可以直接消费任意 COLMAP 词树文件。

### 6.2 匹配筛选的三个层次

1. **最近邻搜索**：CPU BF、FLANN 或 CUDA BF 找候选。
2. **外观约束**：最佳距离、ratio test、mutual check。
3. **几何约束**：E/F/H RANSAC、guided rematching 后重新验证。

ratio test 的直觉是“最佳匹配必须显著优于次佳”，写成 `d1 < ratio × d2`。但 `d` 的精确定义要看后端契约，不能把平方欧氏距离、欧氏距离、角距离阈值混用。cross-check 要求双向最佳一致，有助于减少歧义，但会损失部分召回。

`PreparedFeatureMatcher` 复用预处理的描述子和索引，避免每个 pair 重复构建。入口：[descriptor_matcher.cpp](../../src/colite/matching/descriptor_matcher.cpp)。

### 6.3 E、F、H 分别解释什么

| 模型 | 约束/含义 | 主要用途 |
|---|---|---|
| F | 像素齐次坐标满足 `x₂ᵀFx₁=0` | 内参不完全可信时的极几何 |
| E | 归一化坐标满足 `x̂₂ᵀEx̂₁=0`，`E=[t]×R` | 标定相机的相对几何 |
| H | `x₂ ∼ Hx₁` | 平面场景或纯旋转等单应关系 |

两相机内参满足 `F=K₂⁻ᵀEK₁⁻¹`。Sampson error 是极几何误差的一阶近似；实际实现还要区分像素阈值与归一化平面阈值。

当前两视图实现：外部 PoseLib 可用时采用七点 F、五点 E 最小求解；缺失时相关路径回退八点法；F/E 非最小细化采用八点，H 使用 DLT。**这个回退与 PnP 是否可用是不同问题**：PnP 另有内置 P3P/EPnP。

模型选择比较 E/F/H 支持，而不是“所有 pair 一律估计 E”。H 的高支持提示平面或全景，但平面具有非零基线时仍可能可初始化；纯旋转不提供可靠平移三角化条件。

默认 `compute_relative_pose=false`，意味着匹配阶段可只持久化矩阵和内点，Mapper 再恢复缺失位姿/视差。不能把“文件里没有相对位姿”直接判为匹配失败。

入口：[two_view_geometry_verifier.cpp](../../src/colite/matching/two_view_geometry_verifier.cpp)、[homography_pose.cpp](../../src/colite/matching/homography_pose.cpp)。

### 6.4 RANSAC 为什么需要自适应停止

教学近似公式：内点率 `w`、最小样本数 `s`、成功置信度 `p` 下，所需次数约为：

$$k\geq\frac{\log(1-p)}{\log(1-w^s)}.$$

较小最小样本能明显降低低内点率下的试验数。实际代码还处理有限总体采样、先验内点率、上下限、完美支持等边界，不能用公式替代源码的停止语义。两视图和 PnP 的最小轮数规则也不应想当然视为完全相同。

入口：[ransac.h](../../include/colite/core/ransac.h)、[image_registrar.cpp](../../src/colite/sfm/image_registrar.cpp)。

### 6.5 Guided matching 是重新搜索

普通全局最近邻可能被错误但外观更相似的特征抢走。已有几何后，在极线带或单应预测区域重新搜索，能找回之前没有进入 raw 的正确匹配。

这不同于“用 F 过滤已有 raw”。项目按 E/F/H 选择相应坐标和约束；guided 更新进入 verified，持久化 raw 保留第一次描述子匹配语义，从而允许仅调整几何时复用 raw。

入口：[guided_matching.cpp](../../src/colite/matching/guided_matching.cpp)、[sift_matching_pipeline.cpp](../../src/colite/matching/sift_matching_pipeline.cpp)。

<a id="s07"></a>
## 7. 增量 SfM：初始化、注册与三角化

### 7.1 初始化不是挑内点最多的一对就结束

初始对需要同时具备足够匹配、正确相对位姿、正深度、足够视差和合理重投影误差。前向运动、纯旋转、近共线射线会使深度不稳定。

从双目近似 `Z=fb/d` 可知，视差 `d` 很小时，相同像素误差会造成更大的深度误差。因此“内点很多但基线极小”的图像对未必适合初始化。

当前流程还包含初始化候选上的三角化、BA、过滤和归一化，再决定是否接受初始模型。`max_num_pair_trials` 与完整 Mapper 的“接受几何后的初始化重建尝试预算”不是同一个概念。

入口：[incremental_initializer.cpp](../../src/colite/sfm/incremental_initializer.cpp)、[incremental_mapper.cpp](../../src/colite/sfm/incremental_mapper.cpp) 中的 `InitializeMappingFromCandidates()` / `RefineInitialPair()`。

### 7.2 下一张图像怎样选

从 verified 匹配关系连接到已经建立的三维点，计算目标图像可见的 3D 点数、已注册邻居、轨迹支持等。当前 `ComputeCandidateScore()` 为：

```text
1000 × visible_points
 + 100 × registered_neighbors
 + 20 × mean_track_length
 + 0.01 × verified_inliers_to_registered_images
```

这是启发式优先级，不是概率，也不是公开 API 的永久契约。可见 3D 支持是主导项；失败次数、候选有效性和重试上限还影响实际调度。

对每个候选都扫描整张 MatchGraph 会浪费时间，因此项目预建按图像组织的 verified 邻接索引。优化时必须保持候选排序和 tie-break 语义，避免把算法顺序变化误当成纯性能优化。

### 7.3 2D–3D 对应与 PnP

```text
新图像关键点
  → 与已注册邻居的 verified 匹配
  → 邻居 Point2D 关联的 Point3D
  → 新图像中的 2D–3D 对应
  → P3P-RANSAC
  → EPnP 非最小内点重估
  → 位姿/允许的内参精化
  → 满足内点条件后注册
```

P3P 可能产生多个候选解，需要在全部对应上评分。当前实现以 P3P 作为最小求解，并用 EPnP 对当前内点做局部重估；不是简单调用 OpenCV 的 PnP 接口。

少量错误 2D–3D 对应会影响位姿，因此不仅要控制内点数量，也要看空间分布、重复三维点、正深度、重投影残差等。

可选 structureless fallback 利用尚未形成普通 2D–3D 支撑的多视几何约束寻找注册机会。它不能被解释为“没有几何对应也能注册”，也不能保证解决任意不连通图。

入口：[image_registrar.cpp](../../src/colite/sfm/image_registrar.cpp)、[structureless_registrar.cpp](../../src/colite/sfm/structureless_registrar.cpp)、[structureless_resection.cpp](../../src/colite/sfm/structureless_resection.cpp)。

### 7.4 Track 操作分别改变什么

| 操作 | 目的 | 必须检查 |
|---|---|---|
| Continue | 把新图像观测接到已有 3D 点 | 新观测是否与已有点几何一致 |
| Create / Triangulate | 从多个射线创建新点 | 视差、正深度、重投影、多视支持 |
| Complete | 沿匹配关系补足现有轨迹 | 防止传播到冲突观测 |
| Merge | 将两个属于同一实体的点合并 | 轨迹兼容、合并后几何、重复图像观测 |
| Retriangulate | 在更完整位姿图上补建或更新点 | 不应绕过同一几何阈值 |
| Filter | 删除坏观测、短轨迹和不稳定点 | 双向一致性、仍有效点的保留 |

项目采用 point-centric 多视图建点，并在新图像注册后先延续轨迹再创建点。局部重三角化与局部 BA 共用共视窗口，减少重复邻域分析。

**为什么不能只取匹配连通分量作为一个点？**重复纹理或一个误匹配就可能把不同物体点连起来；连通性只是候选关系，最终还要满足一个点对多相机的几何约束。

入口：[incremental_triangulator.cpp](../../src/colite/sfm/incremental_triangulator.cpp)、[observation_filter.cpp](../../src/colite/sfm/observation_filter.cpp)。

### 7.5 增量循环的可讲解伪代码

```text
初始化或加载已有模型
建立只读匹配邻接缓存
while 存在可尝试的未注册图像:
    按可见点与邻域支持排序
    尝试 PnP，必要时走已启用的 fallback
    if 注册成功:
        记录变化点与新增点 ID 边界
        continue / triangulate / local retriangulate
        迭代 local BA → complete / merge → filter
        若图像数或点数增长达到条件：global refinement
    else:
        记录失败与次数
        在预算内重试；停滞时尝试全局精化后恢复注册
完成全局补全、重三角化、BA 与过滤
保存结果与诊断
```

局部 BA 默认最多多轮精化，首轮可用稳健损失、后续转二次损失；全局精化受增长比例/频率及变化比例控制。低层结构体默认值可能被标准 CLI 配置覆盖，调参应沿“解析器 → controller options → 核心 options”追踪。

<a id="s08"></a>
## 8. Bundle Adjustment 深入理解

### 8.1 优化什么

对观测集合 `O`，重投影 BA 的基本形式是：

$$\min_{R_i,t_i,K_j,X_k}\sum_{(i,k)\in O}
\rho\left(\left\|\pi(K_{c(i)},R_iX_k+t_i)-u_{ik}\right\|^2\right).$$

其中 `c(i)` 将图像映射到共享相机，`ρ` 为可选稳健损失。启用位置先验时另加相机中心与先验位置的残差，权重由其不确定性等参数控制。

BA 的责任是对已有观测优化几何；观测是否错误、是否需要补全或合并仍由外层流程处理。错误关联不能仅靠增加迭代次数解决。

### 8.2 为什么要固定 gauge

单目重投影对全局 Sim(3) 变化不敏感：3 个旋转、3 个平移和 1 个尺度自由度。若全部变量自由，线性化系统存在不可观方向。

项目的 `GaugeTranslationConstraints()`：

- 优先使用已经固定的有效位姿，否则选择一个锚点位姿；
- 固定一个位姿消除六个自由度；
- 再找具有非零基线的相机，固定合适的平移分量约束尺度；
- 若已有两个不同中心的固定相机，尺度已受到约束；
- 会跳过重合中心，不能机械固定“第二张图像的 x”。

入口：[bundle_adjustment_utils.h](../../src/colite/sfm/bundle_adjustment_utils.h)。测试包含竖直基线、重合相机中心和未观测图像不能作为锚点等情况，见 [global_bundle_adjuster_test.cpp](../test/sfm/global_bundle_adjuster_test.cpp)。

### 8.3 Schur complement 为什么适合 BA

令相机参数增量为 `δc`，点增量为 `δp`，线性系统可抽象为：

$$\begin{bmatrix}U&W\\W^T&V\end{bmatrix}
\begin{bmatrix}\delta c\\\delta p\end{bmatrix}
=\begin{bmatrix}b_c\\b_p\end{bmatrix}.$$

一个观测只连接一个相机和一个点，点块 `V` 具有易消元结构。先消点得到：

$$(U-WV^{-1}W^T)\delta c=b_c-WV^{-1}b_p.$$

先求较小相机系统，再回代点增量，比把全部参数当成一般稠密矩阵更高效。

当前共用求解器配置按图像规模选择 `DENSE_SCHUR`、可用时的 `SPARSE_SCHUR` 或 `ITERATIVE_SCHUR`，迭代路径使用 `SCHUR_JACOBI`。小问题可能只用单线程，避免并行调度开销超过收益。

这解释了为什么“线程配置为 20”不等于“每次 Ceres 都使用 20 线程”。

### 8.4 局部 BA 最关键的约束边界

局部 BA 不只是从全局 BA 中截取几张图片。它要明确：哪些位姿、点、内参可以动，哪些外部观测用于固定约束。

当前设计包括：

1. 按共视关系选局部图像窗口。
2. 新增点和修改的短轨迹可进入显式 scope。
3. 对可变点纳入必要的完整外部观测，外部相机位姿固定。
4. 未完整覆盖的稳定点不能任意自由移动。
5. **共享内参只有在局部目标覆盖使用该相机的全部已注册图像时才开放。**

举例：100 张照片共享一个 `Camera`，局部窗口只有 6 张。若仅凭这 6 张优化焦距，另外 94 张的投影也会改变，但其残差并没有参与同等约束，可能出现“局部误差下降，全局几何恶化”。项目对此冻结内参。

入口：[local_bundle_adjuster.h](../../include/colite/sfm/local_bundle_adjuster.h)、[local_bundle_adjuster.cpp](../../src/colite/sfm/local_bundle_adjuster.cpp)。重点测试：`KeepsIncompletelyObservedPointsFixed`、`ScopedChangesKeepCompleteExternalConstraints`、`ScopedLongTracksVaryOnlyWhenNew`。

### 8.5 收敛指标的正确解读

- 同一次 BA 前后，固定残差集合下的 cost 可比较。
- 不同精化轮次会增加/删除观测，因此跨轮 cost 不能直接当成下降比例。
- 平均重投影误差降低可能来自删除大量难观测，必须同时看剩余观测数、注册率、track 长度及误差尾部。
- 观察 `num_invalid_steps`、不成功步数、内参范围和共同观测误差，有助于判断数值问题。
- 外层结构更新稳定与内层优化收敛是两件事：BA 收敛后新增观测，仍需要再次优化。

当前摘要区分 `global_ba_first_*` 与 `global_ba_last_*`，最终模型统计从保存模型计算。详见 [CLI 参考](../../docs/cli_reference.md)。

<a id="s09"></a>
## 9. 多模型、全局与层次重建

### 9.1 多模型和续建

verified 图不连通或部分图像无法纳入同一模型时，Reconstruction Manager 可产生多个独立模型。最大模型用于兼容后续主要流程，但不能把它等同于“所有输入都成功”。

已有模型续建时按图像名称重映射 ID，恢复内参、位姿、点与轨迹。跨模型的数字 ID 没有天然对应关系，续建必须检查名称、相机和观测兼容性。

普通多模型合并默认关闭，显式配置后才尝试。层次算法内部的局部模型合并是另一条流程，不能与该默认开关混淆。

### 9.2 为什么模型合并用 Sim(3)

两个独立单目重建各自有尺度，需估计：

$$X_B=sRX_A+t,\quad s>0.$$

项目通过 verified 关系建立 3D–3D 对应，鲁棒估计 Sim(3)，再合并相机、点和观测，并执行后续精化。对应不足或几何退化时保留独立模型，强行拼接容易制造整体错误。

入口：[reconstruction_manager.cpp](../../src/colite/sfm/reconstruction_manager.cpp)、[similarity_transform.cpp](../../src/colite/sfm/similarity_transform.cpp)。

### 9.3 三种 Mapper 的区别

| 方式 | 流程 | 优点 | 难点 |
|---|---|---|---|
| Incremental | 初始化后逐张注册，穿插 BA | 局部几何可逐步验证 | 注册顺序、漂移、重复优化成本 |
| Global | view graph → 旋转平均 → 全局定位 → 三角化 → BA | 从整体位姿图求解 | 错误边、平移方向退化、尺度约束 |
| Hierarchical | 重叠分区 → 局部增量 → Sim(3) 合并 → BA | 局部子问题可并行 | 重叠不足、合并失败、资源预算 |

全局路径当前还通过固定旋转等分阶段 BA 控制求解；层次路径对失败局部合并可重试，并记录未合并数量。入口：[global_mapper.cpp](../../src/colite/sfm/global_mapper.cpp)、[rotation_averager.cpp](../../src/colite/sfm/rotation_averager.cpp)、[global_positioner.cpp](../../src/colite/sfm/global_positioner.cpp)、[hierarchical_mapper.cpp](../../src/colite/sfm/hierarchical_mapper.cpp)。

不能把“采用全局 SfM”理解为具有实时闭环与定位能力的 SLAM 系统；本项目主线是离线多视图重建。

<a id="s10"></a>
## 10. MVS：去畸变、PatchMatch 与 Fusion

### 10.1 去畸变 workspace

将多种相机模型转换为适合稠密匹配的 PINHOLE 相机与去畸变图像，同时更新内参尺寸、观测坐标并保留稀疏颜色。缩放分辨率必须同步改变内参，不能只缩图片。

入口：[image_undistorter.cpp](../../src/colite/mvs/image_undistorter.cpp)、[image_workspace.cpp](../../src/colite/mvs/image_workspace.cpp)。

### 10.2 Source view 选择

每张 reference image 不必与所有图像计算光度代价。共享稀疏点、视差、尺度和覆盖率用于评价 source。视角太近缺乏深度辨识度，太远则外观差异、遮挡和投影变形更大。

PatchMatch source 集与 Fusion overlap 集分开：前者控制每像素候选评估成本；后者控制跨图像融合遍历。当前持久化 Fusion 的重叠视图数量独立配置，标准默认最多检查 50 张，不能沿用较小的 PatchMatch source 上限。

入口：[mvs_pipeline.cpp](../../src/colite/mvs/mvs_pipeline.cpp)、[recon_mvs_controller.cpp](../../src/colite/controllers/recon_mvs_controller.cpp)。

### 10.3 PatchMatch 的深度与法线假设

对 reference 像素维护深度 `d` 和法线 `n`，相当于局部平面假设。利用该平面和相机关系，把参考窗口投影到 source，计算光度一致性代价。

```text
稀疏深度统计与初值
  → 初始化深度/法线
  → 邻域传播已有较好平面
  → 随机扰动深度与法线
  → 多 source 光度/几何评分
  → 接受更优候选
  → 多轮扫描或 checkerboard 更新
  → 几何精化与输出过滤
```

传播利用相邻像素属于相近表面的先验；随机搜索防止只复制局部错误。CPU/CUDA 使用同一数据契约，但调度与浮点运算可能不同，不能默认逐位一致。

自动深度范围按每视图正稀疏深度的 1%–99% 分位数并扩展上下界；项目流程使用下界乘 0.75、上界乘 1.25。相比 min/max，这能避免单个远端异常点把搜索区间拉得过大。它仍依赖稀疏覆盖，稀疏点没有覆盖的真实远景可能需要额外配置。

入口：[patch_match.h](../../include/colite/mvs/patch_match.h)、[patch_match.cpp](../../src/colite/mvs/patch_match.cpp)、[patch_match_cuda.cu](../../src/colite/mvs/patch_match_cuda.cu)。

### 10.4 NCC、几何一致性与 source 概率

教学上，ZNCC 可写为：

$$\mathrm{NCC}(A,B)=\frac{\sum_p(A_p-\bar A)(B_p-\bar B)}{\sqrt{\sum_p(A_p-\bar A)^2\sum_p(B_p-\bar B)^2}}.$$

它对局部亮度偏移和线性尺度变化有一定鲁棒性，但弱纹理区域方差过小，代价缺乏区分力。实现包含方差下限，可使用 bilateral weighting，使窗口中心附近且颜色相近的像素权重更高。

项目还支持动态 source probability、directional HMM、几何先验和 CDF 抽样。可按以下直觉理解：并非每个 source 在每个像素都同样可靠，遮挡和视角变化会让可靠性随空间变化；方向消息和后验更新利用局部连续性，抽样降低全面评估成本。

几何一致性通过跨视图投影和 source depth 检查约束假设。**优化中的几何代价、最终光度过滤、最终几何过滤是不同环节**，不能把它们当作一个开关。不同 source 的最低光度代价也不一定来自真实表面。

底层 `PatchMatchStereoOptions` 的构造默认用于核心调用和测试，CLI/controller 会组装发布参数；不要直接把某个底层 `window_radius=2` 当成产品默认值。

### 10.5 法线符号为什么要规范化

平面单应代价对 `n` 和 `-n` 可能不敏感，但 Fusion 的法线夹角检查敏感。两幅图深度正确、法线符号相反时，会错误拒绝同一表面。

项目在输出与持久化 Fusion 加载路径统一把法线朝向参考相机。一般只需检测法线与相机到点方向的符号关系并按需翻转，不应改变平面几何本身。

### 10.6 Fusion：从多个深度观测得到一个点

每个有效 seed 像素反投影得到候选世界点，沿候选视图逐步寻找一致观测。典型检查包括：

- source 是否有有效深度、法线；
- source 再投影到 reference 的像素误差；
- 相对深度误差；
- 法线角度；
- 观测数量、重复图像与 visited 状态。

接受的 track 再稳健聚合坐标、法线和颜色，并保存可见性。

**核心设计：遍历可以从 current observation 扩展，几何检查必须保持相对原始 seed 的基准。**

例如 A→B 偏 1 mm、B→C 再偏 1 mm，若每跳都只相对当前点验证，长链可积累明显漂移，把相邻表面连接起来。seed-relative 检查限制的是整条融合轨迹的空间一致性。

当前 Fusion 核心位于较大的 [patch_match.cpp](../../src/colite/mvs/patch_match.cpp)，不能只根据文件名到 `dense_cloud.cpp` 寻找全部融合逻辑；`dense_cloud` 还包含点云后处理与数据操作。

### 10.7 图结构与并发的边界

- 持久化 Fusion 可以按 source scoring 得到的有序重叠图像重新投影；核心 API 也保留显式 consistency graph 模式。
- graph 不存在时使用相应 fallback；“没有 graph”与“有尺寸但零连接的 graph”语义不同。
- 过滤后的无效像素会同步体现在深度、法线等持久化数据里。
- 并行按像素带工作，以原子 CAS 认领 visited；线程局部累积结果再合并。
- CAS 竞争可能改变少量边界 seed 的归属，点数可能有极小非确定性；几何阈值没有因此放宽。

入口：[patch_match_test.cpp](../test/mvs/patch_match_test.cpp)、[dense_map_test.cpp](../test/mvs/dense_map_test.cpp)、[模块实现说明](module_implementation.md)。

<a id="s11"></a>
## 11. 表面重建、简化与纹理

### 11.1 Poisson 与 Delaunay

| 项目 | Poisson | Delaunay + graph cut |
|---|---|---|
| 主要输入 | 有向点云，即位置与法线 | 点、相机及可见射线 |
| 原理 | 从法线场恢复隐式表面并提取等值面 | 四面体空间划分后判定内部/外部 |
| 优势 | 平滑、能形成连续表面 | 利用观测可见性与自由空间 |
| 风险 | 错法线、异常点及不合理填补 | 退化剖分、射线权重、可见性错误 |
| 实现 | 仓库内 PoissonRecon | CGAL + s-t min-cut 等 |

Poisson 的概念解释可从 `Δχ=∇·V` 理解：法线约束指示函数梯度，但具体求解由集成库完成，不能称为项目独立手写整套 Poisson 求解器。

Delaunay 的四面体对应图节点，相邻面建立边，source/sink 容量与可见射线编码内外偏好，最小割后提取边界。严格共球等退化输入对插入顺序和数值扰动敏感，不能只拿两个面数比较就判断正确。

项目曾修复无限四面体相关问题：CGAL 无限顶点没有有效几何坐标，不能当作普通顶点参加射线求交。该例适合说明“理解几何库语义比只调参更重要”。

入口：[meshing.cpp](../../src/colite/mvs/meshing.cpp)、[min_st_graph_cut.h](../../src/colite/mvs/min_st_graph_cut.h)、[PoissonRecon 来源说明](../../thirdparty/PoissonRecon/README.colite.md)。

### 11.2 QEM 简化

一个平面 `ax+by+cz+d=0` 对齐次顶点 `v=[x,y,z,1]ᵀ` 的距离平方可写为 `vᵀQv`，其中 `Q=ppᵀ`。累积邻接面的 quadric，评估边折叠到候选位置的误差。

项目使用空间 QEM 最优点，奇异时比较端点/中点；为开放边界加入加权约束，检查退化、翻面及完整 link 条件，必要时拒绝折叠。

因此 `target_face_ratio` 是目标，不保证一定达到。严格保护拓扑与强行压到固定面数之间有实际取舍。颜色通过浮点中间值插值，非平凡简化后重新计算法线。

入口：[mesh_simplifier.cpp](../../src/colite/mvs/mesh_simplifier.cpp)、[meshing_test.cpp](../test/mvs/meshing_test.cpp)。

### 11.3 纹理不只是投影一张照片

```text
标定视图评分
  → BVH 射线遮挡检查
  → 邻域标签平滑与小视图岛处理
  → 同视图相邻面形成 patch
  → atlas packing
  → 全局相机曝光偏移
  → 局部 seam 顶点偏移场
  → UV 与颜色烘焙
```

BVH 加快三角面遮挡查询，避免每次与所有面求交。必须排除当前面和合理的邻接自交，并控制目标端容差，过大容差会把真实遮挡放过。

纹理接缝来自曝光、白平衡、残余几何误差和视图分配不连续。常量相机颜色偏移校正全局曝光，局部边界顶点偏移场校正空间变化色差。它不等价于已经实现完整的局部 Poisson seam blending。

当前无可靠视图的面默认映射到中性 atlas texel；顶点色 fallback 需要显式启用。部分旧概况文档仍写默认顶点色补丁，应以 [mesh_texturer.cpp](../../src/colite/mvs/mesh_texturer.cpp) 的当前逻辑为准。

标准纹理产物是引用 PNG 的 textured PLY，可选 OBJ/MTL 扩展；UV 原点与图像坐标原点不同，写出和加载要保持约定。

<a id="s12"></a>
## 12. 文件格式、缓存与断点恢复

### 12.1 两类 workspace 不要混淆

SfM 文件工作区的典型结构：

```text
workspace/
  cameras.txt
  images.tsv
  features/<image_id>.bin
  matches/raw_matches.tsv
  matches/verified_matches.tsv
  cache/features.txt
  cache/matching.txt
  cache/geometry.txt
  cache/<其他阶段>.txt
  sparse/                    主模型与多模型索引/子目录
```

完整自动流程的典型对外产物：

```text
output/
  sfm/                       主稀疏模型及相关输出
  mvs/
    images/                  去畸变图像
    sparse/                  去畸变相机和模型
    stereo/depth_maps/
    stereo/normal_maps/
    stereo/consistency_graphs*/
    fused.ply
    fused.ply.vis
  surface/
    meshed-poisson.ply        或 meshed-delaunay.ply
    mesh-simplified.ply
    textured/mesh.ply
  .colite/stages/
```

这是布局示意，不表示所有入口都写完全相同目录。独立 `mapper --output_path DIR` 新建时输出 `DIR/0`、`DIR/1`；续建已有模型时直接输出到 `DIR`。内部 workspace 最大模型缓存与用户导出目录也不是一回事。

### 12.2 特征与几何交换

feature v3 保存内部关键点、descriptor 元数据及可选原始 COLMAP 2/4/6 列 shape 表示，校验覆盖形状与描述子；仍支持读取 v1/v2。保留原始仿射形状避免经 scale/orientation 往返时丢掉 shear 等信息。

verified v2 在 pair 层保存 F/E/H、可选位姿与 presence bits，避免“字段不存在”被误写成“全零字段存在”。支持空 pair 也很重要：空 pair 与未执行过该 pair 并非同一语义。

COLMAP SQLite 交换由离线 Python 桥接脚本负责；运行时没有因此改成 SQLite。三文件模型、特征交换、完整数据库工程快照是不同范围。

入口：[sfm_workspace.cpp](../../src/colite/io/sfm_workspace.cpp)、[导入桥](../../scripts/convert_colmap_database_to_colite_workspace.py)、[导出桥](../../scripts/convert_colite_workspace_to_colmap_database.py)。

### 12.3 三套互相关联的有效性机制

| 机制 | 主要负责 | 关键条件 |
|---|---|---|
| SfM `cache/*.txt` | 特征、匹配、几何、稀疏内部复用 | 配置身份、依赖、输出清单、完成标记和校验 |
| CLI `.colite/stages/*.json` | 独立 stage / 自动编排恢复 | complete、输入/参数/输出指纹、输出存在 |
| GUI workflow state | 用户看到的阶段产物是否仍适用 | 有效参数、输入身份、阶段记录与产物校验 |

GUI 发现“已有文件”不应自动把它当成当前结果；CLI 看到退出码 0 也不能忽略缺失输出。

### 12.4 分层失效为什么重要

```text
特征身份 → raw matching 身份 → geometry 身份 → sparse 身份
```

| 修改 | 合理复用范围 |
|---|---|
| 修改特征提取/遮罩 | 下游匹配、几何、模型都需重新判断 |
| 修改匹配 ratio 或后端 | 可保留特征；匹配及下游失效 |
| 修改两视图阈值/guided | 可保留 canonical raw；重算几何及下游 |
| 切换 Mapper 算法/BA 参数 | 可保留前端，模型缓存身份区分 |
| 修改 Fusion 参数 | 不应无故重算光度 PatchMatch |
| 删除一个已声明子模型或纹理文件 | 对应缓存/阶段不能继续命中 |

算法代码变化但参数没变也可能产生新结果，所以身份需要 `algorithm_version` 或等价实现版本。光度图复用另由 `.colite/photometric_cache.txt` 管理，记录可信归属与完整性。

### 12.5 崩溃和半写入的处理

SfM 私有 cache schema 2 用完成标记和 FNV 校验识别完整记录，通过临时文件关闭后发布，避免把截断文件当成有效缓存。Windows 上无法直接覆盖 rename 时，替换过程可能短暂没有 manifest；缓存未命中是可接受的保守结果。

stage 完成后检查声明输出，并记录 `complete` 或 `failed`；光度缓存另外具有 `running → complete` 生命周期。不要把某一机制的状态枚举套到所有 manifest 上。

指纹并非统一对所有文件逐字节做密码学摘要：许多普通产物采用递归路径、大小、修改时间；特征 payload、遮罩和续建模型等有自己的校验/内容身份规则。它适合工程缓存，但不能夸大为完整内容寻址存储。

`--resume` 仅在身份与产物都满足条件时跳过；`--force` 强制执行，二者互斥。`--dry_run` 用于校验和显示计划，不运行算法；仍可能检查参数和相关文件身份，不应承诺“绝对零文件访问”。

入口：[stage.cpp](../../src/colite/exe/stage.cpp)、[stage_test.cpp](../test/integration/stage_test.cpp)、[SfM workspace 集成测试](../test/integration/sfm_workspace_and_commands_test.cpp)。

<a id="s13"></a>
## 13. 并行、CUDA 与内存优化

### 13.1 线程预算比“到处开线程”更重要

项目的 `parallel::parallel_for_` 使用持久工作线程，减少反复创建线程的成本。实现处理工作异常并回传调用者；嵌套/并发占用同一并行区域时会走串行回退，避免无节制扩大并行度。

控制器使用作用域对象设置与恢复线程数，属于 RAII 的典型应用。Mapper 的线程预算与 FeatureMatching 的线程预算分开，Ceres 再根据问题规模决定实际并行。

入口：[parallel.cpp](../../src/colite/core/parallel.cpp)、[parallel_test.cpp](../test/core/parallel_test.cpp)。当前线程数设置具有共享运行时语义，因此不能据此承诺库中多个任意任务可完全独立地同时调整线程预算。

### 13.2 数据生命周期优化

| 手段 | 避免的开销 | 需保持的语义 |
|---|---|---|
| 描述子按行延迟读取 | Mapper 常驻所有 descriptor | 校验、行顺序、索引 |
| 观测邻接 CSR | 每个小 vector 分配和重复邻接副本 | 原遍历顺序、重复边语义 |
| 预建候选图像邻接 | 每轮所有候选扫描全图 | 候选统计与排序 |
| GPU scratch 复用 | 反复 malloc/free、handle 创建 | 后续调用仍可重新创建 |
| 阶段结束主动释放 | 上一阶段资源与下一阶段峰值重叠 | 输出先完成，引用不悬空 |
| 灰度/RGB 按阶段加载 | 同时驻留不需要的图像表示 | PatchMatch 与 Fusion 的颜色需求 |
| worker 局部缓冲复用 | 每个像素/track 重复分配 | 无跨 worker 数据竞争 |
| 有界图像缓存 | 大数据所有 maps 无界驻留 | 淘汰后按需重新加载 |

CSR 用 `offsets` 与连续 IDs 表达变长邻接：第 i 个节点的邻居区间为 `[offsets[i], offsets[i+1])`。它提高局部性、减少分配，但需要额外构建步骤；修改频繁的结构通常先用便于追加的表示，再压缩。

### 13.3 GPU 加速仍受端到端瓶颈限制

SIFT 的尺度空间、匹配的批量点积、PatchMatch 的逐像素候选评估适合 GPU；数据上传、图像解码、CPU 几何验证、BA 和文件写出仍可能限制整体加速。

当前 CUDA matcher 包含整数点积优化路径：支持的架构使用 WMMA，部分维度使用 DP4A，其他编译目标保留 cuBLAS 路径。优化要求保留 SIFT 距离、ratio、cross-check 和相同分数下的索引选择，不能只以矩阵乘法更快作为正确性证据。

入口：[descriptor_matcher_cuda.cu](../../src/colite/matching/descriptor_matcher_cuda.cu)、[sift_matching_pipeline.cpp](../../src/colite/matching/sift_matching_pipeline.cpp)。

按 Amdahl 定律，若某部分占总耗时 p，提速 s 倍，总加速为 `1 / ((1-p)+p/s)`。因此先按阶段测量，再决定优化 CPU、GPU、I/O 还是缓存。

### 13.4 一个常见的内存误判

cache 容量从 32 增到 36 可能显著提速，因为活跃集刚好不再反复淘汰；这不是算法复杂度突然改变，而是工作集越过缓存容量导致的抖动。

同样，释放 C++ 容器不保证进程 RSS 立即下降：分配器可能保留空闲页，CUDA runtime/library 也可能保留资源。RSS、堆中存活对象大小和显存占用应分别记录。

### 13.5 AVX2 与 Eigen ABI

不能为了加速 SIFT 就给整个库无差别添加 AVX2。跨编译单元传递 Eigen 类型时，向量化和对齐配置不一致可能引发 ABI 问题。当前 CMake 将 AVX2 限制到不跨该边界传递 Eigen 类型的 SIFT 内核。

这是面试中很好的 C++ 工程例子：性能优化除了数学等价，还必须考虑对象布局、对齐和编译边界。

<a id="s14"></a>
## 14. Qt 桌面工作台

### 14.1 GUI 是真实计算流程的控制面

```text
Project / 参数草稿
  → parameter_schema：有效值、条件、校验
  → task_plan：生成 CLI 参数列表和阶段校验
  → TaskRunner：QProcess、日志、队列与进程归属
  → 产物解析和 workflow_state
  → 照片、特征/匹配、点云/网格/纹理显示
```

GUI 不把同一套 SfM 算法再实现一次。项目通过同目录原生 CLI 执行，能力由 `colite --capabilities` 探测；旧 WSL 配置和桥接代码主要用于历史兼容与测试，不是当前默认计算后端。

### 14.2 项目、参数与计划

- `Project` 保存稳定工程 ID、图像映射、工作目录、结果路径、参数；项目 schema 为 1，未知版本拒绝加载。
- `QSaveFile` 用于项目原子保存，尽量避免半写入项目文件。
- 参数定义集中于 `parameter_schema.cpp`，对话框、执行计划、有效性计算共用有效参数。
- 隐藏且不适用的算法参数不进入实际计划；未编辑字段保留原有 JSON 语义。
- 参数草稿与已经提交的运行请求分离，防止运行中 UI 编辑悄悄改写当前任务配置。

入口：[project.cpp](../../gui/project/project.cpp)、[parameter_schema.cpp](../../gui/workflow/parameter_schema.cpp)、[parameter_dialog.cpp](../../gui/widgets/parameter_dialog.cpp)、[task_plan.cpp](../../gui/workflow/task_plan.cpp)。

### 14.3 任务状态机

```text
Idle → Running → Succeeded / Failed
          ↓
     PauseRequested → Paused → Running
          ↓              ↓
        Aborting → Aborted
```

这是主要路径示意，具体状态转移以 `TaskRunner` 为准。

“暂停”的语义是当前 CLI 步骤完成后，不再启动下一步骤；不具备任意算法指令位置的暂停能力。最后一步执行完时任务正常完成，不会凭空产生可恢复的下一步。中止结束本次任务，重跑时由后端判断有效产物能否复用。

`QProcess` 直接传程序和参数数组，不通过拼接 shell 字符串执行。Windows 使用 Job Object 归属进程树，Linux 使用独立进程组，中止处理任务自己的进程而非所有同名程序。

进程退出码 0 后仍异步校验产物；缺失/损坏文件不能显示成功。入口：[task_runner.h](../../gui/workflow/task_runner.h)、[task_runner.cpp](../../gui/workflow/task_runner.cpp)、[artifact_validator.cpp](../../gui/workflow/artifact_validator.cpp)。

### 14.4 异步结果为什么需要 generation/token

用户先选 A，再很快选 B，如果 A 读取更慢，其结果可能最后返回。只依赖“哪个 future 先结束”会让界面显示 A 覆盖 B。

解决思路是提交时记录请求身份，完成时核对当前 generation/选择状态；过期结果拒绝应用。任务产物校验也有类似 token 判断。取消计算和拒绝过期结果是互补措施，有些底层解码本身不能立即取消。

三维显示有独立缓存预算、点数采样和文件读取限制，这些约束影响查看，不应回写改变原始重建结果。不能用显示点数衡量算法点云大小。

入口：[main_window.cpp](../../gui/app/main_window.cpp)、[scene_view.cpp](../../gui/widgets/scene_view.cpp)、[feature_view.cpp](../../gui/widgets/feature_view.cpp)、[UI 回归](../test/gui/ui_tests.cpp)。

### 14.5 阶段有效性比“文件存在”更严格

`OutputState` 有 `Missing`、`Unverified`、`Current`、`Stale`。工程可能已有旧结果，但输入、模型或参数发生改变，因此文件存在不代表当前有效。

同一 UI 节点可对应多个 CLI 步骤，例如表面节点追加简化，最终产物校验后才记成功。UI 流程节点数、`Stage` 枚举数量和 CLI 子进程数不要求一一对应。

入口：[workflow_state.cpp](../../gui/workflow/workflow_state.cpp)、[gui_tests.cpp](../test/gui/gui_tests.cpp)。

<a id="s15"></a>
## 15. 构建、运行与测试实践

以下是学习者可执行的练习命令，不是本文编写时已经跑过的验证记录。数据、依赖和平台按实际环境准备。

### 15.1 先确认构建身份

```bash
# Linux / WSL，从项目根目录执行
git status --short
git rev-parse HEAD
cmake --list-presets
```

关键 CMake 开关：

| 选项 | 作用 |
|---|---|
| `COLITE_BUILD_TESTS` | 核心测试 |
| `COLITE_BUILD_GUI` | 可选桌面工作台，默认关闭 |
| `COLITE_ENABLE_CUDA_SIFT` | CUDA 特征提取 |
| `COLITE_ENABLE_CUDA_MATCHER` | CUDA 描述子匹配 |
| `COLITE_ENABLE_CUDA_MVS` | CUDA PatchMatch |
| `COLITE_ENABLE_AVX2` | 指定 CPU SIFT 内核优化 |
| `COLITE_ENABLE_POISSON_MESHING` | 仓库内 PoissonRecon |
| `COLITE_ENABLE_DELAUNAY_MESHING` | CGAL 可用时的 Delaunay |
| `COLITE_ENABLE_ONNX` | ONNX 学习前端 |

CPU 学习构建：

```bash
cmake --preset wsl-release
cmake --build --preset wsl-release --parallel 2
ctest --preset wsl-release

COLITE="$PWD/dev/output/build-wsl-release/src/colite/exe/colite"
"$COLITE" --version
"$COLITE" --capabilities
"$COLITE" --help
```

CUDA 学习构建使用 `wsl-colite-cuda` preset，并将程序路径替换为对应构建目录。检查实际 `CMakeCache.txt`，不能只凭目录名判断是否启用了 CUDA/PoseLib/CGAL/ONNX。

Windows 和桌面依赖见 [桌面构建文档](windows_development.md)。其中某些历史脚本入口未必包含于当前检出，复制命令前先检查文件；本文优先给出当前存在的 CMake preset 和通用构建入口。

### 15.2 从单步骤学习 SfM

在同一 Bash 会话中运行；把图像路径替换成自己的数据。只有确认所有图片确实共享内参时才加 `--ImageReader.single_camera 1`。

```bash
IMAGES=/absolute/path/to/images
OUT="dev/output/learning_sfm_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"

"$COLITE" feature_extractor \
  --image_path "$IMAGES" \
  --Colite.workspace_path "$OUT/workspace" \
  --FeatureExtraction.type SIFT \
  --FeatureExtraction.num_threads 4 \
  --SiftExtraction.max_num_features 8192 \
  --Colite.feature_extractor vlsift

"$COLITE" exhaustive_matcher \
  --Colite.workspace_path "$OUT/workspace" \
  --FeatureMatching.type SIFT_BRUTEFORCE \
  --FeatureMatching.use_gpu 0 \
  --SiftMatching.max_ratio 0.8 \
  --SiftMatching.cross_check 1 \
  --FeatureMatching.guided_matching 1

"$COLITE" mapper \
  --Colite.workspace_path "$OUT/workspace" \
  --output_path "$OUT/sparse" \
  --Colite.output_format both
```

第一次练习建议 10–30 张重叠良好的照片，确保有平移视差、清晰纹理。每一步之后查看对应 `summary`、特征行数、pair 数、注册图像数，而不是只检查最后的 PLY。

新建独立 Mapper 的最大模型通常在 `"$OUT/sparse/0"`，应以实际输出为准。可用以下入口进一步分析：

```bash
"$COLITE" model_analyzer --help
"$COLITE" compare_colmap --help
"$COLITE" image_undistorter --help
"$COLITE" patch_match_stereo --help
"$COLITE" stereo_fusion --help
```

### 15.3 先查看完整流程计划

```bash
"$COLITE" recon_auto \
  --image_path "$IMAGES" \
  --output_path "$OUT/auto" \
  --sfm.Colite.feature_extractor vlsift \
  --sfm.FeatureMatching.use_gpu 0 \
  --mvs.Colite.patch_match_backend cpu \
  --dry_run
```

确认后移除 `--dry_run` 执行。CPU MVS 可能较慢，分辨率和迭代的准确参数先查 `recon_auto --help` / `recon_mvs --help` 与 [CLI 参考](../../docs/cli_reference.md)，不要随意用旧扁平参数替代当前命名。

完整流程使用 `--sfm.<option>` 与 `--mvs.<option>` 传递所属阶段参数。计划运行也会先做参数合法性检查。

### 15.4 最值得读的测试

| 学习目标 | 测试文件 | 应观察的契约 |
|---|---|---|
| Camera / Pose | [camera_test](../test/core/camera_test.cpp)、[geometry_test](../test/core/geometry_test.cpp) | 投影、反投影与几何边界 |
| 双向观测 | [reconstruction_test](../test/core/reconstruction_test.cpp) | 删除、添加和关联一致性 |
| 后端行为 | [sift_reference_consistency_test](../test/features/sift_reference_consistency_test.cpp) | 参考语义与坐标/descriptor |
| 模型推理 | [official_onnx_golden_test](../test/features/official_onnx_golden_test.cpp) | 真实模型及线程释放 |
| guided 匹配 | [guided_matching_test](../test/matching/guided_matching_test.cpp) | 是否能重新找到有效匹配 |
| 初始化/注册 | [incremental_initializer_test](../test/sfm/incremental_initializer_test.cpp)、[image_registrar_test](../test/sfm/image_registrar_test.cpp) | 退化拒绝、位姿与内点 |
| 局部 BA | [local_bundle_adjuster_test](../test/sfm/local_bundle_adjuster_test.cpp) | 完整外部约束和共享相机 |
| 全局 BA | [global_bundle_adjuster_test](../test/sfm/global_bundle_adjuster_test.cpp) | gauge、内参、误差下降 |
| 稠密图 | [patch_match_test](../test/mvs/patch_match_test.cpp)、[dense_map_test](../test/mvs/dense_map_test.cpp) | 深度、法线、过滤与格式 |
| 表面/纹理 | [meshing_test](../test/mvs/meshing_test.cpp)、[mesh_texturer_test](../test/mvs/mesh_texturer_test.cpp) | 拓扑、UV、颜色与文件 |
| 恢复语义 | [stage_test](../test/integration/stage_test.cpp) | 缺失/截断文件不能命中 |
| 架构边界 | [sfm_dependency_boundary_test](../test/integration/sfm_dependency_boundary_test.cpp) | 依赖与控制器分层 |
| GUI | [gui_tests](../test/gui/gui_tests.cpp)、[ui_tests](../test/gui/ui_tests.cpp) | 任务队列、参数和异步归属 |

定向执行示例：

```bash
ctest --test-dir dev/output/build-wsl-release -N
ctest --test-dir dev/output/build-wsl-release \
  -R 'LocalBundleAdjusterTest|GlobalBundleAdjusterTest|StageContractTest' \
  --output-on-failure
git diff --check
```

测试名称以 `ctest -N` 列出的当前构建为准；ONNX/CUDA 等测试还可能因依赖或设备缺失而跳过。测试“已发现”“通过”“跳过”必须分开记录。

### 15.5 一次实验应留下什么

使用独立 `dev/output/<实验名>_<日期>/`，附 `测试说明.md`，记录：源码/构建身份、输入、完整参数、实际后端、线程、缓存冷热、时间、RSS/显存、注册和观测统计、质量指标及产物位置。

不要让旧 workspace 的缓存使对照实验变成“一边计算，一边读取旧结果”。公开仓库不分发真实图像数据集，现有文档中的 House、mine、building-18 并不保证在当前机器存在。

<a id="s16"></a>
## 16. 效果评估与性能证据

### 16.1 SfM 质量如何判断

| 指标 | 能说明什么 | 单独使用的缺陷 |
|---|---|---|
| 注册图像数/比例 | 覆盖与鲁棒性 | 错误位姿也可能被注册 |
| 3D 点数 | 结构数量 | 短轨迹或异常点也会增加数量 |
| 观测数、track 长度分布 | 跨视图约束支持 | 长错误轨迹也可能存在 |
| 重投影误差均值/分位数 | 图像域拟合程度 | 过拟合内参、删观测可降低误差 |
| 对齐后的相机/结构误差 | 相对真值或参考几何一致性 | 依赖对应关系和对齐方法 |
| 连通分量/模型数 | 图的碎片化程度 | 最大模型统计可能掩盖遗漏 |

独立重建之间先按共同相机中心做适当 Sim(3) 对齐；不要直接用相同 `point3D_id` 配对，也不要把未对齐欧氏距离解释成精度差。

### 16.2 MVS 质量如何判断

至少分开两种实验：

1. **固定公共相机实验**：控制位姿/内参，评估 MVS 本身。
2. **原图自动全流程**：包括 SfM 误差与未注册视图，评估端到端效果。

点云/网格有真值时可看距离阈值下 precision、recall、F-score，并报告阈值与单位；没有真值时只能谨慎讨论参考输出差异、平面性、异常尾部等，不能宣称绝对更准。

还应记录深度覆盖、共同有效区域误差、法线一致性、边界/非流形边、有效 UV 面比例、接缝色差。缺失视图不能从召回分母偷偷删除。

相关入口：[evaluate_navi_pipeline.py](../script/evaluate_navi_pipeline.py)、[evaluate_navi_mvs.py](../script/evaluate_navi_mvs.py)、[compare_fused_clouds.py](../script/compare_fused_clouds.py)、[analyze_texture_seams.py](../script/analyze_texture_seams.py)。

### 16.3 可用于学习的历史性能案例

旧开发仓库的《第九轮 SfM 资源报告》记录了 2026-10-22～23 的同机三轮中位数：

| 场景 | 范围 | Colite 时间 | COLMAP 时间 | Colite 峰值 RSS | COLMAP 峰值 RSS |
|---|---|---:|---:|---:|---:|
| NAVI 301 帧 | 提取+匹配+Mapper | 132.873 s | 159.544 s | 654.18 MiB | 455.00 MiB |
| mine 127 张 | 提取+匹配+Mapper | 195.049 s | 226.234 s | 1153.46 MiB | 850.94 MiB |

该报告口径为原生 Linux 文件系统、独立命令组成的 SfM 流程，包含进程启动/I/O/退出；提取和匹配请求 8 线程、Mapper 自动预算。两端各用自己的前端并固定共享参数；详细构建、GPU、图像尺寸和缓存信息应结合原报告及其环境记录核实。这里没有补猜未列出的配置，也不把它当成当前工作树新基准。

可得出的有限结论：两场景中该轮 Colite 流程较快，两端各三轮全部注册；Colite 的 Mapper/完整流程 RSS 仍较高。时间改善约为 16.7% 和 13.8%，不能改写为“所有阶段都比 COLMAP 快且更省内存”。

报告还记录优化前后 feature/raw/verified 文件一致，点与轨迹保持、位姿有微小浮点差异。这类“性能 + 语义保持”证据比单一耗时更有说服力。

### 16.4 面试中如何使用数字

每个数字应能回答：什么版本、什么数据、什么阶段、什么参数、什么后端、是否冷缓存、重复几次、是否保持质量。

如果无法追溯原始运行，只说“仓库历史报告记录了……，我学习了其方法”，不要说“我亲测提升了……”。当前版本仍有场景相关质量缺口，见 旧开发仓库的《发布质量状态》，其中的历史指标也不能自动代表今天的代码。

<a id="s17"></a>
## 17. 故障诊断与设计复盘

### 17.1 按阶段定位，而不是先改所有阈值

| 现象 | 优先检查 | 对应入口 |
|---|---|---|
| 某些图像几乎无特征 | 清晰度、遮罩、EXIF 坐标、尺寸、预算 | `feature_extractor` / `feature_mask` |
| raw 多、verified 很少 | 重复纹理、内参、距离语义、几何阈值 | `descriptor_matcher` / verifier |
| 图像图断裂 | pair 策略是否漏边、检索召回、guided | pair generator / graph 分析脚本 |
| 初始化失败 | 视差、纯旋转、正深度、前向运动 | initializer |
| 有 verified 边但注册失败 | 可见 3D 支持、对应歧义、PnP 内点 | registrar / mapping summary |
| 局部 BA 后其他图像变差 | 共享内参、外部观测、可变点 scope | local bundle adjuster |
| BA cost 异常或无效步 | gauge、投影数值、内参范围、错误轨迹 | BA summary / camera |
| 点云出现远端薄片 | 稀疏深度异常、搜索区间、几何代价 | PatchMatch |
| 平面融合成坑洼表面 | seed-relative 检查、漂移、法线方向 | Fusion |
| Fusion 明显变慢 | 活跃视图与 cache、maps I/O、诊断开关 | controller / image workspace |
| 网格不稳定或破面 | 异常点、法线、可见性、Delaunay 退化 | meshing |
| 纹理碎块或错贴 | 遮挡容差、视图岛、fallback、UV 原点 | texturer |
| 改参数后仍显示旧结果 | 参数是否进入身份、缓存和 GUI 状态 | cache / workflow_state |
| GUI 切图后内容跳回 | 异步请求 token、缓存 key、选择归属 | main_window / feature_view |

### 17.2 五个值得深入复盘的工程问题

**案例 A：局部优化为什么破坏全局？**

触发：局部窗口外仍有图像共享内参，或可变点的外部观测被截断。根因：被修改变量影响了未纳入目标的观测。修复思路：限制内参可变条件、为可变点保留外部固定观测。验证：检查窗口外误差、轨迹和共享相机参数，而不仅是局部 cost。

**案例 B：为什么半个输出文件也会被错误复用？**

触发：进程中断、产物被截断、某个子目录成员缺失。根因：只判断顶层目录或退出码。修复思路：完整声明输出、递归指纹、完成标记、临时文件发布。验证：专门删除/截断输出成员，确认阶段重新执行。

**案例 C：为什么逐跳正确的 Fusion 仍会漂移？**

触发：沿连续但倾斜/相邻表面的长轨迹。根因：每跳改变几何参考基准，局部误差累积。修复思路：遍历与几何基准分离，固定 seed。验证：合成平面、相邻表面、track 长度与远端误差。

**案例 D：为什么线程退出才出现推理阻塞？**

触发：工作线程持有 ONNX session thread-local 缓存并走线程析构路径。修复思路：在工作批次完成后、正常控制流中显式释放，作用域守卫覆盖异常退出。验证：线程完成与 join、真实模型推理、重复批次。不能只用一次主线程推理成功证明问题已解决。

**案例 E：为何一个“等价”内存优化改变了结果？**

可能原因：CSR 压缩改变边顺序、去重改变权重、并行归约顺序不同、候选同分顺序变化、量化规则变更。验证：从特征→raw→verified→注册顺序→track→几何逐级比对，找到第一次偏离；不能只比较最终点数。

这些是基于当前实现与项目记录整理的复盘框架，不是对个人历史贡献的认定。

<a id="s18"></a>
## 18. 面试介绍与项目亮点

### 18.1 30 秒项目介绍模板

> Colite 是一个 C++17 的多视图三维重建项目，覆盖照片到稀疏相机、稠密点云、网格和纹理的完整流程。核心采用经典多视图几何和 Ceres 优化，部分计算支持 CUDA，也有可选学习特征。工程上通过文件 workspace 和阶段缓存解耦各步骤，并提供 Qt 桌面工作台。我主要负责/深入研究的是【真实模块】，重点解决【真实问题】，用【实际证据】验证。

### 18.2 三分钟讲述顺序

1. **问题与输入输出（约 20 秒）**：为什么需要从图像重建三维，项目面向什么流程。
2. **架构（约 30 秒）**：CLI/controller/algorithm/I/O/GUI 分层，端到端数据如何流动。
3. **个人工作（约 60 秒）**：一个具体难点、根因、方案、替代方案和选择理由。
4. **验证（约 40 秒）**：合成回归、真实数据、同输入 A/B、冷缓存性能与质量保持。
5. **边界（约 30 秒）**：当前还不擅长什么，下一步如何验证或改进。

不要试图在三分钟内背完所有模块。选择两条最熟悉的纵向链路，例如“匹配→注册→BA”和“任务计划→进程→产物校验”。

### 18.3 可选择的技术亮点

| 方向 | 可讲的深度 | 需要准备的证据 |
|---|---|---|
| 多视图几何 | E/F/H、PnP、退化、轨迹一致性 | 小型几何例子和相关测试 |
| 数值优化 | gauge、共享内参、局部 scope、Schur | 残差公式、变量/固定块、误差指标 |
| 高性能计算 | CSR、描述子生命周期、GPU scratch | 阶段耗时、RSS、质量保持 |
| 可靠流水线 | 分层身份、manifest、原子发布 | 截断/缺失/参数改变的回归 |
| C++ 工程 | RAII、move-only 资源、异常传播、ABI | 实际类和调用生命周期 |
| 桌面工程 | 状态机、进程树、异步 token、模型缓存 | GUI 测试和实际交互 |
| 评估方法 | 固定前端/固定相机与端到端隔离 | 对照实验设计、对齐与指标 |

### 18.4 简历表述模板

只在确实参与相关工作时使用，并填入自己可复现的数据：

- “实现/完善【模块】的【具体机制】，解决【触发条件】下的【问题】，通过【测试/场景】验证【正确性指标】。”
- “优化【热点】的数据布局与资源生命周期，在【硬件、数据、参数】下使【阶段】中位耗时由【A】降至【B】，同时保持【匹配/轨迹/误差】。”
- “设计【阶段】缓存身份与产物校验，覆盖参数变化、缺失输出、截断文件等恢复场景。”

避免：“独立从零实现所有 SfM/MVS”“全面超过 COLMAP”“支持所有相机/所有数据集”“端到端实时”“有 GUI 所以算法已完整验收”。这些表述超出了当前代码与证据能支持的范围。

<a id="s19"></a>
## 19. 面试问答与追问

### Q1：SfM 和 SLAM 有什么区别？

本项目 SfM 面向离线照片集合，重点是联合重建质量、完整性及批量优化。SLAM 通常还要求在线定位、地图实时更新和时延约束。两者共享多视图几何，但不能因为有位姿估计和 BA 就说项目是实时 SLAM。

**追问：**若要改成在线系统，需重新设计输入流、增量状态、时延预算、后台优化、回环及故障恢复。

### Q2：为什么有匹配点就能求三维？为什么还会失败？

相机位姿已知后，匹配像素定义多条空间射线，三角化寻找共同点。噪声导致射线不严格相交；小视差、错匹配、位姿错误和退化构型会使解不稳定或无意义。项目用正深度、重投影和三角化角度等条件过滤。

### Q3：为什么 `t` 不是相机位置？

位姿表示世界到相机，`Xc=RXw+t`。相机中心在自身坐标为零，解 `0=RC+t` 得 `C=-Rᵀt`。这是检查导出、可视化和 Sim(3) 对齐最常见的基础题。

### Q4：E 和 F 的区别是什么？

E 作用于去畸变的归一化坐标，包含标定相机的相对旋转和平移方向；F 作用于像素齐次坐标，吸收内参影响。两者通过内参矩阵关联。只有 E/F 和内点并不保证有稳定可三角化基线。

### Q5：为什么还要估计 H？

平面或纯旋转可由单应关系解释。如果只估 E/F，可能把退化场景误当普通三维。高 H 支持是模型选择信号；有平移的平面与纯旋转还需进一步区分。

### Q6：ratio test 和 cross-check 能否替代 RANSAC？

不能。前两者约束描述子歧义与双向一致，重复纹理仍可能双向错误匹配。RANSAC 检验是否共同支持一个几何模型，它们处理不同层次的问题。

### Q7：为什么 guided matching 能增加内点？

已有几何将搜索限制在合理区域，排除全局外观干扰项，可能找出原 raw 中没有的对应。它需要重新搜索而非只过滤旧匹配，也要防止不可靠初始几何强化错误。

### Q8：为什么同样设置 8192 个 SIFT 特征，两后端时间仍不可直接比较？

后端对尺度层、方向复制、预算截断和归一化的语义可能不同，实际描述子数不一定相同。还要固定分辨率、first octave、图像预处理及实际后端。

### Q9：PnP 与两视图相对位姿估计有什么区别？

PnP 使用已知世界三维点与新图像二维观测，求绝对 world→camera 位姿；两视图从两组二维对应估计相对关系，平移尺度通常未知。项目 PnP 使用 P3P 假设和 EPnP 内点重估。

### Q10：为什么增量 SfM 会受注册顺序影响？

早期位姿和点决定后续 2D–3D 支撑，误差与轨迹拓扑会逐步传播。候选评分、局部 BA、增长触发全局精化和停滞恢复降低这种影响，但不保证完全顺序无关。

### Q11：局部 BA 为什么可能要固定共享内参？

内参属于 Camera，多个 Image 共用。局部目标没有覆盖所有使用该相机的图像时，更新内参会影响未纳入目标的投影。当前实现要求完整覆盖才开放共享内参。

### Q12：固定第一台相机就消除了所有自由度吗？

没有，只消除全局刚体六自由度，单目尺度仍可变化。还要固定非零基线相关自由度或加入有效尺度先验。项目跳过重合相机中心，选择有支撑的平移坐标。

### Q13：为什么四元数还需要 manifold？

旋转只有三个自由度，单位四元数有四个参数且受单位长度约束。manifold 使优化增量位于合法旋转空间，避免把四元数当普通四维向量自由优化。

### Q14：BA cost 越低是否越好？

固定同一目标时通常代表拟合改善；跨目标不能直接比较。删除坏点会降低总 cost，删掉大量正确困难观测也会。需要共同观测误差、注册覆盖、轨迹和真值指标。

### Q15：为什么 Track 修改要通过一致性接口？

同一关系在 Image 的 Point2D 和 Point3D Track 两边表示。只删一边会产生悬挂引用或重复关联，之后 BA、着色、模型导出都可能出错。

### Q16：为什么多模型合并不能只做刚体变换？

独立单目模型的尺度不同，需要 Sim(3)。若已有可靠共同尺度可约束为 SE(3)，但不能默认所有输入有米制尺度。

### Q17：为什么 MVS 先去畸变？

将不同畸变相机统一到针孔 workspace，简化平面投影和采样。变换时必须同步更新内参与稀疏观测，单独去畸变图片会破坏相机几何。

### Q18：PatchMatch 为什么同时估计深度和法线？

局部表面通常有斜率，法线与深度定义局部平面，用平面单应把整个窗口映射到 source，比把邻域都当同一深度更适合倾斜表面。

### Q19：光度一致性为什么不够？

重复纹理、反光、弱纹理及遮挡可产生低光度代价的错误假设。跨视图深度和重投影一致性增加几何约束，但多视图一致的错误表面仍可能存在，所以还需评估。

### Q20：Fusion 为什么固定 seed，而不是每一步用当前点？

逐跳容许误差会沿链累积，可能跨越不同表面。固定 seed 将全轨迹限制到同一个几何参考；current 只负责找到下一候选。

### Q21：深度正常但 Fusion 点数少，可能是什么原因？

法线方向不一致、过严阈值、source overlap 太少、无图被误建为零支持 graph、通道布局错误或上游位姿问题。先固定 maps 分析 Fusion，不要同时重跑所有阶段。

### Q22：为什么 Poisson 输入需要法线？

法线提供有向表面约束。方向乱或错误会改变隐式表面求解，即使位置看起来不错也可能生成异常表面。项目统一法线朝向并通过具体数据验证。

### Q23：QEM 为什么不能总达到目标面数？

某些折叠会翻面、退化、破坏 link 条件或合并不同边界，必须拒绝。拓扑保护优先时，目标比例只能作为优化目标。

### Q24：为什么有缓存还要 `algorithm_version`？

相同输入和参数在算法语义变化后可能输出不同结果。只哈希参数无法感知代码改变，显式实现版本用于让旧缓存失效。

### Q25：FNV 校验、文件指纹和密码学哈希有什么区别？

项目的 FNV 用于快速完整性检查，不是安全认证；大小/mtime 指纹更便宜但不保证内容完全相同；内容哈希更严格但要读取全部数据。不同用途选择不同成本，不能统称强内容校验。

### Q26：为什么 GUI 暂停只能在阶段之间？

CLI 未提供任意算法内暂停协议。GUI 只能等当前子进程正常完成，再阻止下一步骤启动。若要真正的算法检查点，需要各算法定义可序列化状态和恢复契约。

### Q27：为什么不直接杀死所有 `colite` 进程？

同机可能存在其他独立任务。任务启动时就建立 Job Object/进程组归属，才能精确终止自己的子进程树，并处理 GUI 异常退出后的资源回收。

### Q28：用了 QtConcurrent，为什么还要检查请求 token？

异步计算完成顺序不等于用户选择顺序；旧任务结果可以最后返回。token 保证仅当前请求更新 UI，取消只是一种减少浪费的补充。

### Q29：如何证明性能优化没有改变算法？

固定输入和配置，从特征、raw、verified、候选顺序、track 到几何逐级比较；可逐字节比较的产物逐字节比较，浮点结果按合理容差，另测真值/误差。多轮冷缓存计时，报告 RSS/显存和质量。

### Q30：下一步最值得改进什么？

先根据目标场景找瓶颈：注册覆盖不足看前端图与注册约束；内存高看 CUDA/MVS 工作集与生命周期；纹理质量不足看可见性和接缝。提出可证伪假设、固定输入对照和验收指标，而不是泛泛说“换更大的网络”或“加更多线程”。

<a id="s20"></a>
## 20. 学习路线与动手练习

### 20.1 两周建议安排

| 时间 | 阅读/操作 | 完成标准 |
|---|---|---|
| 第 1 天 | 架构、CMake、CLI 注册、核心对象 | 能画数据流，讲清三个入口 |
| 第 2 天 | Camera/Pose/Track 与核心测试 | 能推导相机中心并解释双向不变量 |
| 第 3 天 | SIFT、遮罩、descriptor 契约 | 能说明后端比较需要固定什么 |
| 第 4 天 | pair、BF/FLANN、guided、E/F/H | 能解释 raw→verified 的变化 |
| 第 5 天 | 初始化、PnP、候选评分 | 能追踪一张图像注册成功或失败 |
| 第 6 天 | 三角化、complete/merge/filter | 能说明一个三维点的生命周期 |
| 第 7 天 | 局部/全局 BA、gauge、Schur | 能写目标函数和固定块策略 |
| 第 8 天 | 多模型、global/hierarchical | 能比较三种 Mapper 的代价 |
| 第 9 天 | 去畸变、PatchMatch、source 选择 | 能画单像素深度估计流程 |
| 第 10 天 | Fusion、图布局、法线 | 能复述 seed 漂移问题 |
| 第 11 天 | Poisson、Delaunay、QEM、纹理 | 能解释每个阶段新增的信息 |
| 第 12 天 | cache/stage/文件交换与测试 | 能设计缓存失效用例 |
| 第 13 天 | GUI、线程池、资源生命周期 | 能解释暂停与异步过期结果 |
| 第 14 天 | 小数据复现、整理个人贡献、模拟追问 | 有可复现命令、结果和三分钟介绍 |

### 20.2 六个高收益练习

**练习一：纸上追踪一个三维点。**从两张图的 raw match 开始，记录 verified、初始化三角化、第三张图 PnP、track 增长、BA、删除坏观测的所有状态变化。回答每一步修改哪些对象。

**练习二：冻结前端比较 Mapper。**在独立 workspace 中复用同一 features/raw/verified，比较增量与全局注册数、轨迹和对齐后位姿。不要把不同前端输出混入后端算法比较。

**练习三：观察局部 BA 约束。**阅读共享 Camera 的测试，在草稿中列出局部图像、外部固定图像、可变点和内参状态。解释若去掉某一约束会如何失败，无需为了学习破坏生产代码。

**练习四：做一张缓存依赖表。**列出遮罩、ratio、几何阈值、Mapper、Fusion 参数分别影响哪些身份。仅在自己的临时副本中删除输出，验证 resume 是否重算。

**练习五：固定 maps 研究 Fusion。**保持相机和深度/法线不变，单独比较 overlap 数、缓存容量、线程数。分别观察时间、RSS、点数和误差，不能把缓存导致的提速当成质量改进。

**练习六：复现 GUI 异步切换。**连续选择不同图像/模型，观察请求身份和更新回调；记录过期结果如何被拒绝。区分数据准备完成与 GPU 上传/绘制完成。

### 20.3 考前自查

- [ ] 不看文档讲出 SfM→MVS→mesh→texture 全链路。
- [ ] 能写 world→camera、相机中心、E/F 关系、BA 目标和 Sim(3)。
- [ ] 能解释至少一个几何退化、一个数值问题、一个并发问题。
- [ ] 能从日志追溯一次注册失败，而不是只说“参数不合适”。
- [ ] 能说明代码真实实现与集成第三方的边界。
- [ ] 有至少一次自己完成的实验，包含参数、缓存、结果和限制。
- [ ] 每个简历指标都能定位原始证据。
- [ ] 明确个人负责范围，能说出未解决问题与下一步验证方法。

<a id="s21"></a>
## 21. 源码阅读索引与术语速查

### 21.1 按问题进入源码

| 想回答的问题 | 首选入口 | 再看 |
|---|---|---|
| 有哪些命令与能力？ | [command.cpp](../../src/colite/exe/command.cpp) | 各命令解析器、`--capabilities` |
| 完整 SfM 如何组织？ | [recon_sfm_controller.cpp](../../src/colite/controllers/recon_sfm_controller.cpp) | options 与 cache identity |
| 单步骤 Mapper 如何复用和导出？ | [controllers/mapper.cpp](../../src/colite/controllers/mapper.cpp) | workspace 与模型管理 |
| 哪些状态属于最终模型？ | [reconstruction.h](../../include/colite/core/reconstruction.h) | image、point2d、point3d、track |
| 匹配方向如何翻转？ | [match_graph.cpp](../../src/colite/core/match_graph.cpp) | verified 读写测试 |
| 何时使用某种 SIFT？ | [sift_extractor.cpp](../../src/colite/features/sift_extractor.cpp) | backends 与 reference tests |
| 如何选 E/F/H？ | [two_view_geometry_verifier.cpp](../../src/colite/matching/two_view_geometry_verifier.cpp) | homography_pose、RANSAC |
| 新图像为何未注册？ | [incremental_mapper.cpp](../../src/colite/sfm/incremental_mapper.cpp) | image_registrar、摘要 |
| Track 如何增加和合并？ | [incremental_triangulator.cpp](../../src/colite/sfm/incremental_triangulator.cpp) | observation_manager/filter |
| BA 为什么固定某个块？ | [local_bundle_adjuster.cpp](../../src/colite/sfm/local_bundle_adjuster.cpp) | bundle_adjustment_utils |
| 全局 SfM 如何工作？ | [global_mapper.cpp](../../src/colite/sfm/global_mapper.cpp) | view_graph、rotation_averager、global_positioner |
| PatchMatch/Fusion 核心在哪里？ | [patch_match.cpp](../../src/colite/mvs/patch_match.cpp) | CUDA 实现与 controller |
| 如何读 COLMAP dense maps？ | [dense_map.cpp](../../src/colite/mvs/dense_map.cpp) | 标准 channel 布局测试 |
| 网格与纹理如何输出？ | [meshing.cpp](../../src/colite/mvs/meshing.cpp)、[textured_mesh_io.cpp](../../src/colite/mvs/textured_mesh_io.cpp) | mesh_simplifier、mesh_texturer |
| 为什么缓存命中/失效？ | [sfm_workspace.cpp](../../src/colite/io/sfm_workspace.cpp)、[stage.cpp](../../src/colite/exe/stage.cpp) | controller identity |
| GUI 参数如何变成命令？ | [parameter_schema.cpp](../../gui/workflow/parameter_schema.cpp)、[task_plan.cpp](../../gui/workflow/task_plan.cpp) | workflow_state |
| GUI 如何暂停/中止？ | [task_runner.cpp](../../gui/workflow/task_runner.cpp) | task_runner.h、GUI contracts |
| 性能如何公平测？ | [benchmark_scene_colmap.py](../script/benchmark_scene_colmap.py) | [开发验证规范](development_guide.md) |

阅读大文件时先搜索函数和调用点，而不是从第一行机械读到最后一行。例如：

```bash
rg -n 'RunIncrementalMapping|RegisterNextImage|ComputeCandidateScore' src/colite/sfm
rg -n 'GaugeTranslationConstraints|CreateSolverOptions' src/colite/sfm
rg -n 'algorithm_version|cache_hit' src/colite/controllers
rg -n 'PauseRequested|generation_|validate' gui/workflow/task_runner.cpp
```

### 21.2 术语速查

| 术语 | 本项目语境 |
|---|---|
| Intrinsics / Extrinsics | 内参 / 外参；外参方向需注明 |
| Pose | 世界到相机的刚体变换 |
| Registration | 为图像估计位姿并纳入重建 |
| Observation | 一张图像里的一个二维特征观测 |
| Track | 同一三维点跨图像的观测集合 |
| Covisibility | 多个图像共同观测三维点的关系 |
| View graph | 图像为节点、两视图几何为边的位姿图 |
| Raw / Verified | 描述子初始匹配 / 通过几何验证的关系 |
| Cheirality | 三维点在相机前方的正深度约束 |
| Gauge | 投影不变导致的不可观自由度 |
| BA | 束调整，联合优化相机与结构 |
| Sim(3) / SE(3) | 带尺度的相似变换 / 刚体变换 |
| Source / Reference | 用于匹配的源视图 / 当前估深度的参考视图 |
| Fusion | 多图深度观测合并为稠密点云 |
| Visibility | 哪些相机支持/看见一个点 |
| CSR | 用 offsets 和连续索引表达稀疏邻接 |
| QEM | 二次误差度量的网格简化 |
| BVH | 包围体层次结构，加速空间求交 |
| Atlas / UV | 纹理图集 / 网格上的纹理坐标 |
| Manifest | 阶段输入、参数、输出和状态记录 |
| RSS | 进程驻留主机内存，不是显存 |
| Golden test | 对可信参考输出/模型行为进行回归验证 |

### 21.3 本文与其他文档如何配合

本文用于系统理解、源码导航和面试准备。完整参数查 [cli_reference.md](../../docs/cli_reference.md)；模块精确行为查 [module_implementation.md](module_implementation.md)；构建环境查 [development_environment.md](windows_development.md) 与 [desktop_build.md](windows_development.md)；实验规范查 [development_guide.md](development_guide.md)。

发生冲突时，先核对当前入口的参数解析、实际构建能力、实现和测试，再追溯历史报告。尤其不要把旧 README 的平台支持、旧纹理 fallback 行为或某次性能结果直接套用到当前工作树。
