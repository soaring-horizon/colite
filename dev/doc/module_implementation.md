# Colite 模块实现说明

本文面向继续开发算法的工程师，说明当前实现、关键语义、代码入口和已知边界。接口与默认值最终以源码和测试为准。

## Core 与并行框架

- `include/colite/core`、`src/colite/core` 定义相机、图像、点、track、pose、重建状态和通用几何。
- `core/parallel` 是持久工作线程池和 `parallel_for_` 实现。CPU SIFT、匹配、Fusion、纹理等优先复用该框架，避免每轮创建线程。
- `Reconstruction` 负责双向 observation/track 一致性；修改观测必须走其接口，不能只改 `Point3D.track` 或 `Image.points2d` 单侧。

`Mapper.num_threads` 在独立 mapper 与组合 SfM 的映射阶段作用于 core/Ceres 预算，
默认 -1，0 同样选可用硬件，运行后恢复调用方配置；Ceres 仍按问题规模决定是否实际并行。
该参数进入映射缓存身份，不与 FeatureMatching.num_threads 混用。

### 特征交换与文件格式

feature v3 在内部关键点之外保留原始 COLMAP 2/4/6 列形状；内部提取器不分配这部分逐点矩阵。
校验覆盖 source 列数、关键点、形状、描述子，延迟读取按实际区段定位描述子，v1/v2 继续可读。
离线导入/导出支持 SIFT uint8↔float/512、ALIKED float 字节、raw 索引和空对；
原始形状不经过度/弧度的往返换算，避免损失 shear/anisotropy。
SIFT 首次量化遵循原生 round/clamp，response 没有数据库对应字段。
verified v2 另保存 row-major F/E/H、optional 位姿、COLMAP configuration 和空对，
可直接离线写入实际 COLMAP 4 schema 并接续 mapper；未迁移算法存储。
缺失的 CALIBRATED/UNCALIBRATED 位姿由E/F恢复，平面/全景由H分解并按正深度/重投影选解；
位姿/视差按需在内存计算，不改写源文件。RIG_CALIBRATED
只允许交换，mapper 明确拒绝；WATERMARK 对不参与建图。
证据见 `output/release_0_1_features_20261101/`、`output/release_0_1_verified_20261101/`。

### 两视图默认行为与位姿恢复

COLMAP4.0命令暴露的13个TwoViewGeometry参数已接入实际算法和缓存身份。compute_relative_pose
默认false，random_seed默认-1（随机），detect_watermark默认true；E仅在两相机有焦距先验时估计。
min_inlier_ratio控制RANSAC预算先验，采样成功概率考虑无放回，动态倍率3；不作为结果接受比例。
stationary过滤在几何验证前执行，multiple逐次剥离内点，水印策略参与选择，多个模型不伪造单一矩阵/位姿。

H分解适配COLMAP4.0的BSD实现并保留版权通知，增加有限值、奇异/尺度保护，支持不同K和任意
非零投影尺度，选择正深度支持最多且重投影最小的候选。修复零minor符号应取+1的边界；精确轴向
平移回归中，错误分解曾带来约1.37px残差，修复后通过1e-6px门限。初始化接受有非零基线的
CALIBRATED/UNCALIBRATED/PLANAR，排除纯旋转。标准Mapper现已重估初始标定几何，
可尝试仅MULTIPLE对应的输入；原生LO细化仍有实现差异，不作全部算法等价承诺。
历史几何验证见`output/release_0_1_geometry_20261101/`，当前初始化验证见
`output/release_0_1_init_geometry_20261101/`。

### AVX2 与 Eigen ABI

AVX2/FMA 只能加到不跨库边界传递 Eigen 对象的局部数值内核，不能加到整个 `colite_core`。如果库内部按 AVX 对齐构造 `FeatureSet`，而测试或调用方按非 AVX ABI 析构，Eigen 的对齐分配/释放约定可能不一致，最终把偏移后的地址传给 `free`。当前 CMake 仅对 `sift_opencv.cpp` 和 `sift_vlfeat.c` 添加整文件 `-mavx2 -mfma`；descriptor matcher 只给内部 uint8 点积函数增加 `target("avx2")`，不得扩大到公共 Eigen ABI。

## SIFT

统一选择：`auto`、`cvsift`、`vlsift`、`cuda_opencv`、`cuda_vlfeat`。`auto` 检测到可用 GPU 时优先 CUDA VLFeat 模式，否则使用 CPU VLFeat 模式。两种 CUDA 模式均使用项目内统一引擎，按 VLFeat / OpenCV 语义选择实现路径；CPU 的 `vlsift`、`cvsift` 是另两条实现。

| 后端 | 输入/语义 | 特点 |
|---|---|---|
| `cvsift` | OpenCV-like，灰度 `[0,255]` | 持久线程池、AVX2/FMA、全局 response top-K |
| `vlsift` | VLFeat/COLMAP-like，灰度 `[0,1]` | 4 octave、COLMAP threshold、最多双方向、descriptor bin 转换 |
| `cuda_opencv` | CUDA OpenCV 语义 | 合成回归检查位置、方向和描述子；真实数据输出还受 octave 等配置影响 |
| `cuda_vlfeat` | CUDA VLFeat 语义 | `+0.5` 像素中心和 descriptor 顺序对齐 CPU VLFeat |

关键实现：

- `src/colite/features/sift_extractor.cpp`：统一入口、RootSIFT、后端选择。
- `src/colite/features/backends/sift_opencv.*`：CPU OpenCV 语义。
- `src/colite/features/backends/sift_vlfeat.*`：CPU VLFeat 语义。
- `src/colite/features/backends/cuda_sift/`：两种 CUDA traits 模式。

OpenCV-like 高斯边界使用周期折叠的 reflect/`REFLECT_101` 映射，支持卷积核宽于极小金字塔层；相关越界回归测试不可删除。VLFeat 的 `max_num_features` 保留完整尺度层，边界层和多方向可使最终 descriptor 数超过预算；CUDA VLFeat 在方向展开后还重复整层裁剪以接近 SiftGPU `-tc2`，仍不是严格行数上限。旧开发仓库的《四后端 301 张三轮对照》 给出真实耗时、主机 RSS、CUDA 池峰值与特征量。

## 匹配与两视图几何

- BF：在 COLMAP 风格 uint8/512 描述子空间执行 dot-product、max distance、ratio 和 cross-check。
- CUDA BF：每张图量化后只上传一次，uint8 描述子、偏置后的 int8 副本、行和及坐标共用一块显存。编译目标支持整数 Tensor Core 且维度是 16 的倍数时，使用 16×16×16 WMMA tile 生成精确整数点积；每个 warp 使用独立且对齐的 shared input，行数补齐到 16，归约只处理真实行。非 16 倍数维度使用 `__dp4a` 点积矩阵，不具备整数 Tensor Core 的编译目标保留 cuBLAS 回退，handle 延迟到实际需要时创建。描述子和补偿、角距离、ratio、cross-check 及同分索引顺序保持一致。工作区按容量复用，并可在批次边界显式释放；已准备的描述子仍可用于后续匹配。`COLITE_ENABLE_CUDA_MATCHER` 控制编译，CLI 为 `--FeatureMatching.type SIFT_BRUTEFORCE --FeatureMatching.use_gpu 1`。
- FLANN：`flann::L2<uint8_t>`，KDTree 和 search 参数向 COLMAP CPU 路径靠齐。
- pair 模式：exhaustive、sequential、spatial、vocabulary tree。
- spatial 必须有所有图像的位置先验，缺失时直接报错，不静默退化。
- vocabulary tree 支持离线持久层次树；A/B 时必须把 builder 与 matcher 分开计时。
- 两视图验证内部估计 E/F/H；PoseLib 可用时，E 最小求解用五点、F 最小求解用七点，并逐一评分七点法的所有实根候选。F/E 的非最小细化仍用八点法；未启用 PoseLib 时，F/E 均回退八点法。支持平面、全景、多模型和退化分类。批量验证按 image pair 使用持久线程池并行计算，最后按 pair 顺序写回，避免 630 对全串行。
- `recon_sfm` 的 guided matching 先用初始 F 建立极线走廊，再在走廊内重新搜索描述子，而不是只过滤首轮匹配；这可以恢复被极线外假近邻压掉的真实对应。CPU 后端预计算查询极线项并遍历 16 px 网格；CUDA 后端先计算精确整数点积，再执行 Fundamental/Sampson 门控和双向前两名归约，不生成或上传 CPU 候选 CSR。
- E/F/H 使用自适应 LO-RANSAC；局部优化只对支持度已经优于当前最优值的假设执行，避免为每个随机假设重复求解和评分大内点集。
- 已知 feature row 且各 pair 已满足有效一对一约束时，一致性检查直接流式 union，保留跨 pair 冲突统计，不再缓存第二份完整边集。包含歧义、无效或缺少元数据的外部匹配时回退原排序路径；按图像使用连续 row 索引，缺元数据保留稀疏索引，边表按上界预分配，union-by-rank 使用 uint8。独立 matcher 保留单独的 raw 检查点，几何对象直接构造到最终容器，省去汇总时的完整复制；落盘后释放匹配图、每图缓冲及 GPU 工作区，避免与进程退出清理重叠。
- exhaustive/weak-pair 批处理会为每张图预量化一次描述子；guided 重搜索同时复用每图 16 px 空间网格。CPU BF 的 uint8/512 点积使用局部 AVX2 target，不改变跨库 Eigen ABI；CUDA BF 复用每图显存缓冲。独立 matcher 的新算 CUDA SIFT BF 路径与 `recon_sfm` 统一复用 `matching/sift_matching_pipeline.cpp`：按 image pair 流水执行初始 GPU 匹配、指定数量的 CPU 几何 worker 和可选 guided GPU 匹配，所有 worker join 后按有序 pair 发布结果；独立 matcher 另存 guided 前 raw 快照，raw / geometry 缓存仍独立恢复。summary 中 `frontend_pipeline_used` 标记启用，`frontend_pipeline_seconds` 是流水线墙钟；三个阶段字段在该模式下是累计工作量，不能直接相加。已有 raw 缓存的几何重算仍走批量验证。CUDA SIFT 提取期间线程池临时为 1，结束后恢复调用方指定线程数，避免后续匹配意外单线程。

主要入口位于 `src/colite/matching` 和 `src/colite/controllers/*matcher*`。

学习前端通过可选 ONNX Runtime 提供 ALIKED N16Rot/N32、ALIKED cosine BF
以及 SIFT/ALIKED LightGlue。官方模型 basename 会自动匹配内置 SHA-256 清单；
自定义显式路径保持离线可用。EXIF Orientation 1–8 在统一图像读取层应用。

全局 SfM 首版位于 `src/colite/sfm/global_mapper.cpp`：verified view graph
依次经过约束筛选、旋转平均、带边尺度的相机中心求解、track 三角化/合并和
全局 BA，并由 `recon_sfm --Colite.mapper global` 调用。该实现已经形成可运行垂直链路，
旋转异常边剔除后会重新求解，定位只消费最终有效边，并通过稀疏 QR 检查秩；
定位过滤每轮重新检查锚点连通分量，不输出无约束相机。固定旋转 BA、重三角化
和观测过滤已接通，但焦距 calibration 与 track 驱动定位仍需增强，不能视为
与完整 GLOMAP 数值行为等价。

层次 SfM 位于 `src/colite/sfm/hierarchical_mapper.cpp`：verified view graph 先按
目标规模、最大规模和重叠图像数分区，每个 cluster 在显式 image-ID 约束下执行
局部增量重建；局部模型按注册规模排序，通过 verified 3D-3D 对应估计鲁棒 Sim(3)
并合并。暂时无法合并的模型会在其他模型并入后重试，以覆盖链式重叠；合并结果最终
执行一次全局 BA。`recon_sfm --Colite.mapper hierarchical` 与
`recon_auto --sfm.Colite.mapper hierarchical` 已接入同一输出协议。局部任务已经支持有界并行，
通过 `--Colite.hierarchical_num_workers` 配置；大规模调度、模型图联合优化和系统 A/B
仍是后续增强项。

structure-less 注册是增量 mapper 的显式回退：PnP 失败后，从至少两个已注册
邻居的 verified relative pose 估计旋转并交会世界坐标平移射线。双视图平移仅作为
方向，距离由已注册邻居的基线决定；中心误差阈值按该基线归一化。共线射线不唯一，
因此明确失败。候选需通过至少两个邻居的正深度、重投影及视差验证，才允许注册
并创建 track。默认关闭。该回退仍不是完整 generalized relative pose 求解器。
`transitive_matcher` 只生成新候选 pair，匹配证据仍来自真实描述子匹配
和 two-view geometry verification。

## Incremental SfM

### Guided/verified 匹配图一致性

`matching/match_graph_consistency` 在 guided matching 和两视图几何验证完成后统一规范
verified correspondences。图像对内按跨图支持度、三视图闭环、Sampson 误差和稳定索引顺序
执行一对一选择；同时统计跨图连通分量中“同一图像出现多个特征”的冲突规模。

跨图冲突不能在相机位姿未知时直接按连通分量删边：House exhaustive 图中少量错误桥接会把大量
真实轨迹连成大组件，硬裁剪会显著损失有效观测。因此 verified 证据保持完整，冲突延后到
pose-aware 阶段处理：

- PnP 注册一张新图时，同一 3D 点只链接该图中重投影误差最小的 inlier 特征；
- track completion 不允许向同一 3D 点加入同一图像的第二个观测；
- merge 遇到同图冲突时，以合并后 3D 位置的重投影误差选出唯一观测，再完成轨迹合并。

`recon_sfm/summary.txt` 会记录 verified 一致性处理前后内点数、pair 冲突数、冲突组件数和冲突
观测数，便于持续回归。

图像导入递归枚举受支持图像并保存相对根目录的通用路径。默认 Auto 分组对齐
COLMAP ImageReader：EXIF Make、Model、焦距标识及宽高完整一致时共享 Camera；
缺字段的图像使用唯一分组。另提供 Single、Per-folder、Per-image，旧
Shared/Individual 名称作为兼容别名。所有组均支持混合目录和重复文件名；
真正共享内参的组要求图像尺寸一致。

焦距初始化中用户显式值优先；EXIF `FocalLengthIn35mmFilm` 使用本图对角线与
43.27 mm 全画幅对角线换算；其次使用 `FocalLength` 与焦平面分辨率；最后使用
可配置的 `default_focal_length_factor × max(width,height)`。组内 prior 取
中位数，并拒绝相对跨度超过 5% 的冲突。该策略在
`controllers/sfm_camera_setup` 中统一实现，完整 `recon_sfm` 和分阶段
`feature_extractor → matcher → mapper` 共用。默认模型改为 SIMPLE_RADIAL；
默认优化焦距和畸变/额外参数，主点固定。

Core 当前登记并完整支持 12 个模型：

`SIMPLE_PINHOLE`、`PINHOLE`、`SIMPLE_RADIAL`、`RADIAL`、`OPENCV`、
`OPENCV_FISHEYE`、`FULL_OPENCV`、`FOV`、`SIMPLE_RADIAL_FISHEYE`、
`RADIAL_FISHEYE`、`THIN_PRISM_FISHEYE`、`RAD_TAN_THIN_PRISM_FISHEYE`。
投影、反投影、BA、去畸变和 text/binary 读写共用同一参数登记表。反投影对
畸变平面使用带数值 Jacobian、信赖半径和回溯的二维求解，再将鱼眼角度平面
转回透视 ray；失败返回明确状态，不输出 NaN。合法性检查覆盖参数个数、有限值、
正焦距、FOV 范围及可配置的异常焦距/畸变阈值。暂不登记 COLMAP 4.0 新增的
4 个模型。

实现位于 `src/colite/sfm`：

- `incremental_initializer`：初始对选择和相对位姿。
- `image_registrar`：2D-3D 注册；使用三点 P3P，PoseLib 缺省时使用内置实现。
- `incremental_triangulator`：Continue、point-centric multi-view Create、complete/merge；一次 Mapper 运行只构建一次只读 correspondence adjacency，所有局部/全局三角化复用。
- `local_bundle_adjuster` / `global_bundle_adjuster`：Ceres BA、参数 mask 和 gauge fixing；Ceres 线程数继承 SfM 控制器的统一线程设置，不再固定为 1。
- `observation_manager` / `observation_filter`：track 冲突、合并、坏点和坏观测清理。
- `reconstruction_manager`：已有模型续建、verified 连通分量枚举、多模型生命周期和模型间
  Sim(3) 合并。

多模型与断点续建语义：

1. 输入模型支持 COLMAP text 和 binary 格式。恢复时以图像名而不是历史 ID 关联当前图像清单，因此可在
   原数据集加入新图或改变枚举顺序；当前图像路径和位置先验保留，历史优化内参、位姿、点及
   track 恢复。
2. 相机模型和图像尺寸必须与当前 schema 兼容；若当前策略要求多个图像共享同一 Camera，而
   输入模型为它们提供了不同内参，则明确报错，不静默选择最后一组参数。
3. 恢复前校验已注册图像的特征数量、坐标和索引顺序与当前 MatchGraph 一致；只有历史
   `POINTS2D` 为空的已注册图像可从当前特征安全补齐。改变 SIFT 后端、参数或特征排序后必须
   重新建模，不能复用旧 track 索引。
4. seed 模型先继续执行 2D-3D 注册。其余图像按 verified 匹配图的连通分量、由大到小重复
   初始化；初始化器和注册候选均受当前分量 image-ID 集约束，避免跨分量污染。
5. 模型合并默认关闭，显式 `Colite.merge_models=1` 才执行。合并只使用 verified 匹配连接的已三角化观测建立一对一 3D-3D 对应，经过确定性鲁棒
   Sim(3) 假设、尺度相关残差门限和全内点重估后，才迁移相机、点与观测。合并后重新执行
   complete/merge、补注册、过滤和全局 BA。
6. `sparse/` 或 `recon_sfm` 输出根目录保存最大模型；`models/<index>/` 保存全部模型。
   `multiple_models=0` 最多保留一个模型，初始化失败仍可尝试后续候选；`merge_models=0` 保留可对齐模型为独立结果。
7. 首个有有效稀疏点的成功模型始终保留，后续模型按配置阈值与有匹配输入图像数一半的较小值筛选。
   不用全部 schema 中的无匹配图像抬高阈值；阈值为 0/1 时仍不能保存只有相机、没有有效点的初始化结果。
8. 增量注册停滞时执行一次全局细化再重试，成功扩展后才允许下一次停滞恢复。有 PoseLib 时，
   `structureless_resection` 可直接使用 verified 2D–2D 匹配求广义相机位姿，补充原有相对位姿射线路径；
   不把不同模型碎片直接合成同一个坐标系。见 旧开发仓库的《NAVI 保存与注册优化》。

incremental、global 与 hierarchical 三种 Mapper 均已形成可运行链路。后两者仍需在
数百至数千图数据集上验证退化行为、内存和 wall time；hierarchical 后续重点是并行局部任务
与模型图联合优化，global 后续重点是更完整的 view-graph calibration、固定旋转的位置/结构
优化和分阶段重三角化。

当前三角化语义：

1. Continue 先检查已三角化候选，以最小 angular error 选择可见点。
2. Create 从 correspondence adjacency 收集多视图观测，生成两视图假设并用 angular error 判内点，再多视图重估。
3. 全局 complete/merge 从 track 全部观测递归传播，merge 使用 track length 加权坐标并验证合并后的全部观测。
4. 全部图像注册后先执行全局 complete/merge 和一次全模型 retriangulate，再重复执行全局 BA、complete/merge 和过滤。收尾细化默认最多 5 轮、观测变化率小于 0.0005 时提前停止；局部使用 Soft L1 尺度 1，全局使用普通最小二乘。尺度约束、不完整局部观测与失败写回保护见 旧开发仓库的《BA 优化记录》。纯孤立双视图 track 默认忽略。

局部 BA 对共享 Camera 有完整覆盖保护：只有局部问题包含该 Camera 的全部已注册图像时，才允许修改其内参；否则内参保持常量，由全局 BA 使用完整观测统一优化。局部 BA 后的观测过滤也只作用于本次调整图像所观测的点，不再每注册一张图就重复过滤整个模型。这两条规则避免局部焦距变化使窗口外观测突然超阈值并被批量删除。

局部/全局/独立 BA 共享 CPU Ceres 控制：function/gradient/parameter tolerance 为
0/1e-4/0，线性迭代上限200，无效步和非单调步连续预算均为10；独立/局部/全局迭代预算
100/25/50。CPU dense/sparse/iterative Schur 根据配置图像规模50/1000分界选择，局部只计
局部窗口，完整外部固定观测不抬高窗口规模；标量残差不足50000时单线程，其余受CPU预算
限制。报告区分请求和Ceres最终使用的求解器。配置在读模型前检查，core API失败时不写回。
独立 BA 支持固定点、单相机位姿/旋转、按原track长度筛选目标；筛选不删除点/观测，
空目标作为不优化处理。非平凡rig和GPU BA仍明确不支持。

该批固定前端在Building18与NAVI03/05/08上保持18/19/2/5张注册，03减少1点/2观测，
点均重投影误差基本相同；同一输入的COLMAP分别18/19/3/5张。BA参数对齐没有解决
05/08初始化和扩展覆盖。独立BA现已在求解前按COLMAP规则清理负深度观测：
仅遍历已注册图像，相机深度须达到double epsilon；删除后不足两条track的整点删除。
清理后无观测时成功保存空点模型；最小track筛选仍只筛选优化目标。预清理不引入
重投影/视差过滤，core求解失败仍不写回。投影函数同步接受恰好epsilon的正深度。
与原生的5组边界模型、TXT/BIN输入输出交叉验证，以及4组正深度BA回归见
`output/release_0_1_ba_negative_depth_20261101/`。正常输入清理计数均为0，NAVI三组
坐标/位姿不变，Building18与旧程序同轮重复的坐标差最大约1.54e-11。
证据见 `output/release_0_1_ba_controls_20261101/`。Mapper、组合SfM和Auto外层共用
`incremental_mapper_v53_resume_model_identity`身份，更新初始重建行为会重算稀疏阶段，
保持已验证特征/匹配缓存可复用。

初始化补齐`Mapper.init_max_forward_motion`（默认0.95，[0,1]），按单位平移z绝对值
严格小于门限筛选，直接初始对和自动选对共用规则。4组固定前端新旧Mapper冷跑均
保留18/19/2/5张及相同点/观测/初始对，NAVI GT指标不变；原生零门限实测与本实现
均无法初始化，证明参数实际控制行为。真实Auto链验证旧冷RUN/热SKIP、新resume RUN/
热SKIP，前端SHA保持；545项中539通过/6条件跳过。该门限没有解决05覆盖差异：
原生优先初始化11/7，本实现6/10；候选组织及标定几何重估是下一定位重点。
证据见`output/release_0_1_init_forward_20261101/`。

后续候选改按焦距先验和首图全图支撑排序，再按邻居先验/内点数选择边，避免只按单边
内点选择扩展性弱的种子。固定前端05改选7/11后注册3张（原2张），与原生11/7起步的
覆盖相同；图像对仍按ID排序，未声称完整初始化调度等价。03保持19张，Pair@5从
90.06%到92.40%，中心RMSE/直径1.613%到1.511%，点2082→1893、观测6827→6527；
共同观测P95为2.360→2.401px。08不变，Building18保持18张。原生也有坏/不完整的局部
模型，不把与原生相近等同于全场景质量足够。44项定向与546项完整测试通过，Auto版本
更新后复用前端并重算稀疏，证据见`output/release_0_1_init_seed_20261101/`。

反投影接口增加可失败结果，仅像素超出可逆域返回空，非法相机/深度仍抛参数异常，
旧的严格接口继续保留。位姿恢复及角度检查忽略无射线样本；E仅估计可反投影子集并
映射回原匹配索引，F/H保留像素信息。鲁棒三角化显式记录无效观测，不为其生成假设
或计分，PnP和structure-less也不使用伪造的零/中心射线。原始特征/verified不改写。
真实08强负畸变BA种子已由接续退出变为5张/324点/1002观测，COLMAP同种子为
5/322/985，GT对准确率相同；正常四场景观测集合及NAVI GT保持。
几何缓存更新为v8、稀疏v44；因此组合流程升级时保留特征并重新估计受影响几何，
再次恢复正确命中。证据见`output/release_0_1_unprojection_20261101/`。

标准初始化现从verified对应重估标定E/F/H/pose（min trials30、init_max_error、
严格视差门限），支持未缓存pose和仅MULTIPLE输入，且不改写原verified。
Mapper.random_seed默认-1并贯通初始化、PnP和PoseLib广义重定位；固定0可复现。
独立image_registrator也统一为COLMAP的12px/30内点/0.25/seed=-1默认，修正其
此前沿用底层4px/12内点/seed0的差异。固定seed0四场景注册保持18/19/3/5；
NAVI默认随机复跑保持注册数但03 GT有波动，注册采样/非线性细化为下一重点。
553项547通过/6条件跳过、MULTIPLE双端初始化、误差门限40→60内点及真实Auto恢复链
见`output/release_0_1_init_geometry_20261101/`；该批当时尚未启用初始两图BA。

绝对位姿注册使用P3P最小采样、EPnP非最小局部重估，
再以Cauchy scale1、DENSE_QR、最多100轮/gradient tolerance1细化位姿；相机和3D点
在此细化中固定，未实现的未知焦距P4PF/内参细化开关不伪装支持。细化共用全局BA
投影/Jacobian内核，不可用解不提交位姿/注册/轨迹。EPnP的COLMAP4.0 BSD适配位于
`thirdparty/colmap/`，不依赖原生运行时或数据库；覆盖畸变、世界尺度/平移、退化和无效射线。
RANSAC支持优先内点数，再比较内点平方像素误差；最多10次递归局部重估仅在内点增长时继续。
与两视图共用原有无放回动态预算/3倍保守系数，PnP的全内点假设也满足最小采样预算。

四场景固定前端注册保持18/19/3/5。03默认三次Pair@5均157/171（91.81%），本轮旧版为
152/154/157；固定0旧版158、新版157，不能据此声称质量全面提高。03共同6390观测P95/P99
从2.449/3.251到2.488/3.306px；与原生共同5815观测P99为3.193对2.852px。
固定初始模型三次随机注册均157；改变初始几何仍有一次156，初始BA/归一化/失败重选
及05/08覆盖、MVS质量仍待继续。31项定向与558项完整回归（552通过/6条件跳过）、
原生BIN读取、分阶段随机及真实Auto恢复链见`output/release_0_1_epnp_20261101/`；
非线性单独与DLT局部解消融分别保存在`release_0_1_pose_refinement_20261101`和
`release_0_1_pose_scoring_20261101`，不把消融中间结果当作发布验收。

初始重建现走共享稳健三角化器（min angle取初始化门限，其他创建/传递/两视图track参数同后续），
再做负深度清理、两图BA、Normalize及点过滤，剩余点必须达到abs_pose最小内点数。
整个候选在独立模型副本中处理，失败不会泄漏内参/位姿/point ID/轨迹到下一个候选。
Mapper少于10张图时全局BA基础迭代加倍、停止容差除10；无绝对位置先验时按相机中心
坐标10%–90%裁剪均值居中，包围盒对角线缩放到10。位置先验扩展保留目标单位。
几何检查不消耗init_num_trials，接受几何后的重建尝试才计数；同轮跨连通分量共用预算，
每次初始化放宽重置预算和已尝试对，续建已有模型计首轮一次尝试。

69项定向、569项完整回归（563通过/6条件跳过）及8组原生CLI对照通过：每轮预算1/2均能
按放宽轮次生成三个断开模型，种子点不足和忽略纯两视图时两端均拒绝；归一化双相机间距均10。
真实四场景仍18/19/3/5张，05改为60点/180观测，原生60/181；共同观测P95/P99为
1.74917/2.34533对1.74867/2.34498px。03 Pair@5固定157/171、默认三次157/158/157，
但03/08共同观测尾部仍高于原生，未解决完整覆盖。08全体P95升高主要因剔除纯两视图点，
保留891条共同观测的P95仅2.53231→2.53450px。证据在
`output/release_0_1_initial_tracks_20261102/`；v49几何过滤和v50初始BA单独消融另行冻结。
MVS代码未变、未重跑扫描GT；05/08 MVS、跨物体GT与最终安装继续验证。

指定初始图像、方向和每图预算已对齐：init_image_id1/2默认-1，单项固定首图，双项固定方向；
init_max_reg_trials默认2只筛选自动首图，种子注册时两图计数，放宽时重置。
初始图像对保留方向，反向匹配索引/相对位姿正确交换，图数据仍保持规范ID键。
48项定向、574项完整回归（568通过/6条件跳过）和26组冻结原生CLI对照通过。
固定种子四场景注册/点/观测、共同观测和GT保持；03默认三次Pair@5均157/171，
尚不能据此宣称完整随机稳定性。真实Auto旧冷/热、新resume/热均符合缓存预期。
每图预算的失败种子夹具采用单线程隔离；原生4线程未访问预期失败种子的原日志保留，
未将其解释成预算语义差异。证据在`output/release_0_1_initial_controls_20261102/`。

公开mapper续建导出已按COLMAP直接写output_path根部的第一个已有模型，
新建仍写编号目录；内部其他分量缓存不删除。导出在缓存命中后同样执行，
同时修复续建缓存与新建使用相同身份的问题：输入路径、选定格式及模型文件内容进入身份，
包含可选rigs/frames；auto仍优先BIN。稳定输入可复用，等长且恢复mtime的内容变化也会重算。
估计数学不变；缓存身份升级v53使历史稀疏缓存失效一次，保留特征和几何。
验证见`output/release_0_1_resume_export_20261102/`。

稀疏点 RGB 仍按注册图像 ID 顺序累加全部有效观测。图像解码与双线性采样使用持久线程池并行，每图结果按原顺序归并，因此颜色求和语义不变；并行解码会以更高峰值内存换取墙钟时间。

在 `building-18` 上 v14 的点数、观测、track 长度和位姿已接近 COLMAP 3.11。剩余差距主要是鲁棒多视图估计器、重投影误差尾部和大规模 correspondence 缓存效率。

## 图像去畸变

实现位于 `src/colite/mvs/image_undistorter.cpp` 和 MVS 控制器。输出 PINHOLE
像素先构造 ray，再通过原相机投影反查源图；稀疏观测去畸变复用 Core 的统一
稳健反投影，支持上述全部12种模型。输出模型同步更新内参、图像尺寸和稀疏观测。

`blank_pixels`、scale 范围和 max image size 控制视场及尺寸。`resolution_level=1` 表示宽高各缩小一级；若去畸变阶段已经缩放，后续 workspace 不重复缩放。

## PatchMatch Stereo

CPU/CUDA 共享 `PatchMatchView`、深度/法线/代价图、source selection 和诊断结构。CUDA 实现位于 `src/colite/mvs/patch_match_cuda.cu`，CPU/调度位于 `patch_match.cpp`。

CUDA 的平面 patch 评价使用 FP32 bilateral ZNCC。每个
reference candidate/source 只组合一次平面单应矩阵，窗口内以行列增量更新齐次
投影坐标，不再为每个 sample 重做世界坐标、外参和内参投影。统计前分别减去参考
中心和单应投影源中心的灰度，避免亮区弱纹理的二阶矩相减抵消；双边权重仍按原始
参考灰度差计算，方差下限与 NCC 定义保持。CPU 使用 double 统计；CUDA 保留 FP32，
投影中心无效时回退首个有效源样本作为统计原点。回归覆盖 15×15 窗口及亮度平移、
弱纹理、跨强边缘、bilateral 开关和 window_step=1/2，对照 CPU double，误差≤2e-5。
NAVI 63帧冷启动复测的取舍见 `output/release_0_1_mvs_photo_20261101/测试说明.md`：
修复数值错误，05/08 融合 F-score 小幅提高；05 精度和 08 深度尾部仍未收敛。

固定相机、800px 的 NAVI 05 修正前阶段归因显示：几何图在 GT 前景上保留
40,466 个像素，其中 14,649 个相对深度误差超过 5%（36.20%）；COLMAP 对应为
26,324 / 5,293（20.11%）。当前大误差中 88.65% 距前景边界超过 5 像素，
86.27% 的同一像素在光度图上已经误配；这是阶段间像素统计，不是候选来源追踪。
直接切换 Fusion 不能关闭主要差距：

| 深度/法向来源 | Fusion | 扫描 precision | recall | F-score | 点数 |
|---|---|---:|---:|---:|---:|
| Colite | Colite | 23.5195% | 0.9684% | 1.8602% | 797 |
| Colite | COLMAP 4.0 | 23.8596% | 0.9633% | 1.8518% | 774 |
| COLMAP | Colite | 46.0123% | 1.1732% | 2.2880% | 446 |
| COLMAP | COLMAP 4.0 | 48.9164% | 1.2221% | 2.3847% | 447 |

交叉运行只替换融合器，默认门限、同一图像/模型、geometric maps 和 800px 保持；
输入 SHA 不变。扫描门限为对角线 0.5%，ROI/采样与默认评估相同，无 ICP。
优先改进光度搜索与几何错误保留，Fusion 的剩余差异另行检查。完整证据在
`output/release_0_1_mvs_search_20261101/stage_transition_audit.json` 和
`output/release_0_1_mvs_propagation_20261101/cross_fusion_05/`，不外推至其他物体。

当前稳健几何共识保留前向侧源中的缺失证据：往返投影失败、无深度或投影越界均计为
截断最大惩罚，再取最低一半；背侧源仍排除。原来先丢弃缺失源再计算分母，会让少量
匹配得到零几何代价。CPU/CUDA 行为一致，四源中一源支持/两源支持/全缺失回归同时
覆盖 best-K 与 CDF，该证据处理在v20引入，当前缓存版本为 `patch_match_v21_selection_history_annealing`。
这接近 COLMAP 的缺失深度惩罚，但稳健聚合仍是 Colite 策略，没有改变过滤门限。

63帧800px冷复测：03召回34.399%→34.549%、P99 22.317%→13.643%；05扫描precision
23.519%→26.199%、F-score 1.860%→1.851%；08 P99 33.061%→32.465%，但F-score
44.352%→43.884%。05 P99略升、08完整率略降，保留修正不代表所有指标单调改善。
真实SfM Building18的320px裁切验证中，有效深度74.30%→73.59%，共同稀疏点P95
0.942%→1.038%、P99 4.210%→3.980%；融合点29027→27471、观测618125→505604。
该建筑没有独立真值，不能以点数减少或稀疏尾部略降宣称总体质量提升。详细输入、完整
指标及取舍见 `output/release_0_1_mvs_missing_support_20261101/测试说明.md`。

长期保留的 COLMAP 对齐能力：

- 共享稀疏点、尺度和覆盖率 source-view scoring；
- bilateral weighted NCC；
- 平面感知传播、随机法线、深度/法线坐标下降扰动；
- forward/backward、four-direction、red-black checkerboard 调度；
- dynamic source-selection probability；
- directional HMM forward-backward message；
- CDF source sampling（常用 15）与 best-K；
- candidate-dependent 几何 pre-cost gate、遮挡/深度冲突过滤；
- photometric pass、geometric refinement 和 consistency graph；
- coarse-to-fine 金字塔、binary dense maps；
- layered texture cache、workspace pool、pinned async H2D/D2H、packed output readback。

生产默认不再用固定 `(0,0,-1)` 法线和 5° 小邻域启动。CUDA 初始化在每个
reference 像素的相机朝向半球上均匀采样法线，初始法线扰动为 90°，优化扰动从
约 1 rad（57.2958°）开始并按迭代自适应收缩；这与 COLMAP 的大范围随机初始化
语义一致，避免屋顶、地面等弱纹理平面被错误法线局部最优锁定。兼容性参数
`--Colite.randomize_initial_normals 0` 可恢复固定法线，两个角度参数也可显式覆盖，
但只应用于诊断/A/B，不应作为质量默认。

大图几何细化不会再保留“全部旧 normal 快照 + 全部新 normal 结果”两套
12-byte/pixel 常驻数组。每个 reference 的旧 normal 所有权随 refinement job
移动，任务完成即释放；全局只保留所有 source 都需要的旧 depth snapshot。
CUDA 输入图像、source 图、source depth 和初值 depth/normal 直接打包到 pinned
staging，不再先构造同尺寸 `std::vector<float>` 再复制；关闭
`--Colite.patch_match_diagnostics` 时，动态 source probability 在设备端初始化，且不再
为了摘要回读整张概率图。算法候选、随机种子、迭代次数和过滤阈值均不变。

动态 source CDF 默认将 NCC-HMM 概率与 COLMAP 式几何先验相乘：小于 1°
的三角化角连续降权，源相机入射角使用 `sigma=0.9` 的概率，并按当前平面单应
映射后的 patch 面积比抑制严重上/下采样源图。该先验只改变 15 次 CDF 抽样权重，
不放宽最终 1 px/1%/法向阈值。House 800 px A/B 中，PatchMatch 墙钟
98.05→98.23 秒，Fusion 点数 287,344→303,978（+5.79%），平均光度代价
0.2635→0.2249。这些是历史 House 实验；0.1 默认 source 选择为 colmap，
`--Colite.source_selection_mode weighted` 保留为显式扩展，cfg 显式源列表优先。

0.1 命令默认不降采样（`Colite.resolution_level=0`、`PatchMatchStereo.max_image_size=-1`），
5 次迭代、窗口半径5、15次源抽样，HMM、几何精化及最终过滤开启，checkerboard 每迭代
4轮红黑更新。低层 API 的轻量默认值不代表命令默认配置；旧 House 快速配置的3轮/
HMM关闭统计只作历史消融。当前默认已在 NAVI 03/05/08 的63帧800px命令复测。

HMM历史概率现在按实际推断更新次数线性退火，从0升至`(N-1)/N`，避免全程固定0.5。
CUDA按每轮红黑/方向更新计步，CPU按其实际推断迭代计步，共享公式；保留低层显式固定权重
用于单步推断/对照，但移除非COLMAP的固定权重CLI入口。标准命令启用自动退火。
`patch_match.tsv`记录`selection_history_schedule`和`selection_history_weights`；CPU/CUDA的
搜索与推断更新频率仍不同，不能把统一公式解释成完整搜索调度相同。

单项CUDA试验63帧800px固定相机：05 recall@1% 3.9104%→4.1901%、扫描F-score 1.8510%→2.5210%；
08对应53.2066%→55.6712%、43.8841%→45.0825%，深度P99 32.4654%→30.2917%。
03 recall/P95改善，F-score微降27.0231%→26.9840%，P99从13.6430%升至16.2430%；
共同像素03 P99也从8.5904%升至9.3792%，未把尾部回退全部归因于覆盖变化。
正式版重新冷跑63帧后，252份深度/法线图与试验版逐文件一致；单线程Fusion完整点记录及vis也一致。
并行Fusion复跑观察到点集微差，正式F-score为03/05/08的26.9785%/2.5208%/45.0824%，
不把并行PLY整文件SHA当作数值等价判据。136项相关（135通过/1跳过）、576项完整
（570通过/6跳过）和CUDA memcheck 0 errors通过。不同物体flowers/02的20帧
Recall@1%为71.3742%（原生69.2631%），F-score50.8256%（原生48.9348%），P99仍略高5.0217%对4.5170%。
这是固定相机、图像三角化公共输入的MVS验收，不替代原始图像自动SfM端到端。证据见`output/release_0_1_mvs_source_support_20261102/`及`release_0_1_cross_object_20261102/`。
Auto同安装路径原位升级验证SfM不变、MVS重算一次再命中；不同argv[0]属于不同阶段命令身份，另保留诊断。
05融合审计显示全前景轨迹135→209，前景点precision 71.79%→75.46%（原生78.28%）；
混合轨迹60→64，但占前景轨迹比例下降，仍有严重误配，未宣称全部混合问题已消除。

无PoseLib纯CPU干净构建575项521通过/54跳过并安装成功，但相同冻结前端03仅10/19注册，
标准PoseLib构建19/19；Building18/05/08分别保持18/3/5。03全部171条verified边没有缓存位姿，
但两种构建在mapper加载时均恢复92条相对位姿，成功增量注册均走普通PnP。
因此差距不能直接归因射线回退或广义重定位；应先隔离三点P3P与六点DLT的最小采样差异。
同路径从无PoseLib替换为有PoseLib程序还会错误命中10图缓存，而有PoseLib冷跑为19；
该缓存错误已实际复现，并在v54按实际core求解后端隔离；真实03双向切换均重算、各自热跑命中。
两套完整测试577/576项均无失败，证据见`output/release_0_1_solver_identity_20261102/`。
v55加入独立命名空间的内置P3P，替换无PoseLib时的DLT；广义resection仍依赖可选PoseLib，
两视图五/七点与八点求解的构建差异也仍需独立验证。

v55固定前端四场景复测内置P3P与标准构建均18/19/3/5，03恢复19图1827点6384观测，
Pair@5°157/171；标准逐观测误差保持。580/579项完整测试分别574/525通过、6/54跳过，
纯CPU干净安装程序的实际冷重建/后端切换缓存测试也通过。
03扩展覆盖时旧有共同观测P99从3.1817升至3.3040px，不将覆盖改善说成尾部收敛。
证据见`output/release_0_1_p3p_20261102/`。这只证明固定前端的普通注册对齐，
不替代无PoseLib两视图回退、原始图像自动流程的独立质量验收。

组合前端现分别缓存首次描述子匹配与几何：`raw_matches.tsv`不含guided更新，
CPU在guided前发布raw，CUDA流水线移动initial对应缓冲后发布；最终verified保留guided结果。
仅改几何参数/求解构建时复用raw；改匹配参数、特征或损坏raw时重算匹配。
冷/热pair诊断均采用canonical raw，避免统计和落盘对应不一致。
Building18 CPU/CUDA接续与冷跑的verified一致，03注册及误差保持，582/581项完整测试无失败，
见`output/release_0_1_raw_cache_20261102/`。该分层不迁移运行时数据库。

特征提取支持原生`ImageReader.mask_path/camera_mask_path`。共享`FeatureMasks`在所有提取后端后
按编码原图坐标过滤，保留描述子/原始shape对应行；EXIF内部朝向映回原图，不缩放遮罩或补特征数。
遮罩内容指纹进入特征缓存及Auto身份；无效/缺失遮罩在计划/跳过前报错。
相机分组、模型图名和遮罩均采用逻辑相对路径，避免符号链接使嵌套目录名丢失。
原生与四SIFT后端逐行对照、真实18图Auto接续和COLMAP读取通过，590/589项完整测试无失败，
见`output/release_0_1_masks_20261102/`。ALIKED模型未启用，本批没有新增其数值质量结论。


几何细化与公开的光度金字塔参数分开：即使 `--Colite.patch_match_pyramid_levels 1`，几何 pass 内部也至少使用 3 层 coarse-to-fine，并执行 1 个继承光度结果的同步 pass；该 pass 的内层迭代数仍由 `--Colite.patch_match_geometric_refinement_iterations` 控制。reference depth/normal 使用光度结果作为初始假设，所有视图的光度 depth 作为不可变 source snapshot。第二个外层同步 pass 在 2296 px 下增加约 103 s 墙钟，只把严格覆盖从 65.84% 提高到 77.37%；单 pass 已高于相同数据上 COLMAP 的历史严格覆盖 61.96%，因此默认不重复。这样保留单层光度阶段的参数/耗时口径，同时避免红黑传播在大面积弱纹理表面停滞。几何代价按 Colite 的 `0.5*(1-ZNCC)` 量纲缩放，源深度无效时使用截断最大惩罚；关闭遮挡/冲突硬门控时，候选直接进入 COLMAP 风格软重投影代价。CUDA 光度分支只评价真实平面单应，不再额外取 ±7.5° 旋转补丁最小值，也不叠加固定 source/incident cost 惩罚。详细原子诊断默认关闭，因为会显著影响 CUDA 热路径。

几何 refinement 默认将光度 source 排名与几何共识解耦：光度部分继续使用动态
selection/best-sample 聚合；几何部分对所有有效 source-depth 的 forward-backward
重投影误差排序，取较低一半均值，并以原权重加入候选代价。CUDA 几何阶段使用正无穷
作为无效哨兵，避免合法的“光度 + 几何”组合代价大于 1 时被误删。House 2296px
相对旧组合点数增加 2.10%，24-NN median/P95 降低 21.52%/10.71%，wall 仅增加
0.26%；可用 `--Colite.robust_geometric_aggregation 0` 恢复旧 source 混排语义。

最终几何一致性图直接构造 CSR offsets/IDs，native binary v2 按连续数组批量写出；构建和第二遍读取过滤均按 `num_threads` 有界并行。结果数组在构图阶段只读，过滤阶段每个任务只修改自己的 view，因此不会改变几何判定和输出顺序。binary dense-map 模式同时覆盖 depth、normal 和 cost，不再把 cost 以十进制文本写入大文件。

历史 `docs/superpowers` 计划中的 source scoring、几何代价、传播、稳定初始化、binary maps、并行缓存、质量诊断、法线 refinement 和 CUDA 对齐任务均已落地，其长期行为已归纳在本节；原计划文件不再保留。

## Stereo Fusion

内存式 `recon_mvs --fuse_stereo` 不再把 PatchMatch 的 depth/normal/cost 先复制到
控制器向量、再由 Fusion API 二次复制；maps 所有权直接移交给共享 view data，最终
dense-map 输出继续复用同一份存储。CUDA geometric refinement 通过不可变 depth
指针引用全局 snapshot，避免每 job 深拷贝 source maps。现在每 GPU 只
保留一个 workspace；refinement 后立即释放全部 device/pinned workspace，
再以最多 2 worker 构建 consistency graph。House 2296px 全流程峰值由 7.09 GiB
降到 5.53 GiB，Fusion core 保持约 29.4 s。

## Incremental Mapper 与 BA 热路径

全局 `CompleteAndMergeTracks` 使用 dirty-set fixed point：第一轮检查全部三维点，后续
只重新检查本轮确实增加观测或发生合并的目标点。Mapper 对每张新注册图完成局部三角化
后只执行一次 completion，不再在每个相邻图对之后重复全图 completion。该策略保留
complete/merge 的收敛语义，同时显著降低 House 的全局 completion 时间。

Local/Global BA 对默认 SIMPLE_PINHOLE、PINHOLE 和 SIMPLE_RADIAL 相机路径使用解析
投影 Jacobian 与相机参数 Jacobian；姿态部分使用包含单位化链式导数的 xyzw 四元数解析
Jacobian。其余九种已登记相机模型保留数值差分回退，因此模型覆盖能力不受影响。
House 回归中 Mapper 为 62.20 s、46,192 点、145,710 观测、平均重投影 1.13196 px，
相对 COLMAP 4.0 的 54.55 s 为 1.14 倍。

全局 track completion 额外处理 verified 组件中的跨中间节点证据。候选阶段按未关联
Point2D 并行执行最多四跳只读 BFS，每个目标保留最多四个最低重投影候选；随后按误差和
观测 ID 确定性排序，在单线程中执行一图一观测检查和 Reconstruction 修改。这样不会在
并行阶段产生数据竞争，也不会因逐 Point3D 重复遍历大组件而拖慢 Mapper。House 得到
146,531 观测、mean track 3.17579、重复观测 0，Mapper 61.92 s。

后续隔离实验把 COLMAP 4.0 数据库 verified 图直接交给 Colite Mapper；Colite 得到
40,495 点、154,880 观测、mean track 3.824670、同图重复观测 0，高于 COLMAP 在
同一图上的 3.738058。Colite 自有图 55.6% 的边无精确三视图闭环，而 COLMAP 为
26.8%，因此剩余长轨迹差距定位到前端图拓扑。此前生产 completion 只在第一次全局
complete/merge 对四跳无安全候选的目标继续第五跳；该基线 House 为 146,640 观测、
mean 3.179876、Mapper 61.653 s。当前首轮允许继续到第六跳，BA/过滤后的重复轮次仍
固定四跳，避免深搜弱连通组件造成耗时回退。

### Guided matching 比率语义

standalone `sequential/exhaustive/spatial/vocab_tree matcher` 支持 `--guided_matching`、`--guided_match_ratio` 和 `--guided_min_inlier_gain`。guided ratio 独立进入 geometry cache hash，不再被 `nearby_match_ratio` 隐式抬高；standalone 默认 0.8，用于对齐 COLMAP High 的同描述子语义。

`recon_sfm` 同样开放 `--guided_match_ratio`，但生产默认暂为 0.95。原因是当前冻结 P1 后，CUDA VLFeat 严格输出 8192 特征/图，0.8 会把 House observations 从 146,640 降到 79,351。调用方可显式用 0.8 做同描述子对照。全局跨图冲突不能在未知位姿时硬拆；House A/B 会把 observations 降到 123,012，因此继续由 PnP、complete/merge 和重投影过滤做位姿感知消歧。

### 最终位姿双描述子轨迹补全

全局 BA 后执行一次 pose-guided completion。对每个尚未观测某注册图像的 Point3D，将其投影到该图像，只搜索 2 px 邻域内的未分配 SIFT 特征；目标描述子必须与轨迹中至少两条已有描述子一致，第二高归一化余弦相似度对应的角距离不得超过 0.301 rad。候选按第二/第一描述子相似度、重投影误差、轨迹长度和稳定 ID 排序，串行提交时再次检查一图一观测约束。新增观测随后进入全局过滤和最终 BA。

mapper 现在使用运行时 `DescriptorSource` 按需加载：启动仍完整验证 v1/v2 特征文件，常驻关键点；先枚举几何候选，再按实际去重引用行数分批读取描述子并计算原有相似度，普通批次矩阵约 64 MiB。同一 track 每批收集一次源行，不同图像并行读取，保留读取前后的源文件检查。组合式 SfM 在匹配完成后同样释放完整描述子。文件格式、排序和阈值不变，提取 / 匹配的默认读取仍为完整矩阵；源文件在延迟数据源存活期间应保持不变。第五轮 mine 三轮内存下降 32.36%，耗时增加 2.29%，详见 旧开发仓库的《第五轮 mapper 报告》。

mapper 的候选评分在整次 mapping 中复用按图像建立的 verified 边索引，保留原图遍历顺序，避免为每张候选反复扫描所有图像对。三角化在整次 mapping 中构建一份不可变 CSR 观测邻接，保留 feature row、重复边及邻居原始次序。局部三角化通过轻量视图查询，全局轨迹补全借用同一份 offsets/edges/观测表，并复用 epoch 访问标记；首轮候选只读阶段快照 point owner，修改提交后后续逐点补全继续读取当前模型。全局精化及 BA 阶段边界在 glibc 上回收已释放的分配器页，保留既有 arena 策略和线程预算；其他平台仍应用结构及生命周期优化。合并失败缓存只存活于本次操作，任意 Point3D 变化使其失效，部分修改的失败不缓存。旧开发仓库的《第六轮 301 帧复测》 保留早期性能基线，最新内存对照见 旧开发仓库的《第九轮内存优化》。

该路径不创建或删除 Point3D，不依赖 verified 巨型冲突组件的深层遍历，也不改变 SIFT 上限与多方向语义。House 配合首轮自适应六跳后得到 152,013 observations、mean track 3.300469、重复观测 0，平均重投影误差 1.118657 px；pose-guided 阶段新增 5,196 observations、耗时 0.105 s，完整 Mapper 为 61.989 s。稀疏阶段缓存版本为 `recon_sfm_resume_multimodel_v6_pose_guided_tracks`，旧 checkpoint 会自动重算 Mapper。

## Stereo Fusion 持久化入口

Fusion 读取持久化 dense maps 和 consistency graph，从 seed 像素沿一致投影构造
track。生产入口按 reference 顺序处理，已完成的早期 reference 不再作为 source
重复遍历；默认不再次做成本很高的 mutual graph 反向查找。source pixel 搜索半径
默认为 0，与 COLMAP 的最近投影像素语义一致。需要兼容低精度旧深度图时仍可显式
增大半径。

持久化 Fusion 默认与 COLMAP 一样保留全部完整视图。显式设置
`--StereoFusion.use_cache 1` 时启用以 `--StereoFusion.cache_size`（GiB，默认 32）
控制的线程安全 LRU；`image_cache_size` 只控制图像 workspace 的缓存数量。缓存项同时
包含缩放后的 RGB 图像、depth、normal、cost（需要时）和 consistency graph。
全局 LRU 锁只保护命中、插入和淘汰，图像解码及 dense map/graph 文件读取在每视图
锁下于全局锁外完成，避免 8 个 worker 被慢 I/O 串行化。淘汰时由正在使用该视图的
`shared_ptr` 保证生命周期。Fusion 不再为全部有效像素预计算 double XYZ、法线和
颜色，只在当前 track 中按需保留这些数据。

完整预加载路径在验证时固定视图所有权，像素遍历借用稳定指针，避免共享引用计数竞争。
受限路径先检查投影、重投影与 visited mask，再读取真正需要的视图。并行读取使用
无 LRU 副作用的 `ReadImage`，不再并发修改图像 workspace 的内部缓存。
融合重叠视图以共享 track 一次性计数和排序，不重复计算仅用于 PatchMatch 的角度、尺度诊断。
独立 Fusion 只构建稀疏采样和重叠索引，不调用完整 PatchMatch 源图评分流程，也不覆盖其诊断文件。
MVS 控制器现在同时约束并恢复 core/OpenCV 线程池，`num_threads` 对 Fusion 实际生效。

COLMAP 去畸变工作区可能同时包含原尺寸 PINHOLE 模型和已缩小的 bitmap。
图像 workspace 按相机模型及工作分辨率决定尺寸，再让 bitmap 匹配该尺寸；内参按实际
宽/高分别缩放，避免仅根据 bitmap 的局部 resize 比例缩放导致焦距错误。
CUDA PatchMatch 每 GPU 保留一个工作区；几何 pass 重算 cost，提前释放光度 pass 的 cost 图。
几何细化完成的 normal/cost 按视图写入临时原生二进制图并释放；几何检查始终读取不可变
深度快照，过滤和最终输出时再有界读回 side maps，成功完成后删除临时目录。
最终 BIN/TXT 格式不受临时编码影响；每批完成的 GPU 任务及阶段边界回收已空闲的分配器页。

PatchMatch 与 Fusion 在控制器中是两个明确的资源生命周期：PatchMatch 先完成最终 dense map 和 native CSR consistency graph 写出并退出作用域，随后 Fusion 才从持久化结果按缓存上限加载。几何一致性图按视图计算、压紧和写出，第二个流式读取 pass 再应用过滤，避免同时保留未过滤深度副本、全部 append-friendly graph 和 COLMAP/native 两套图。默认只写 native graph；reader 同时兼容旧 native v1、当前 CSR v2 和 COLMAP 格式。

自动 PatchMatch 深度范围与 COLMAP 对齐：每视图对正稀疏深度排序，取 1%–99% 分位数，并分别乘以 0.75/1.25 扩展。不得改回原始最小/最大值；单个稀疏远端异常点会显著扩张 CUDA 逆深度搜索范围，使低视差远平面假设通过几何一致性并在 Fusion 中形成远端薄片。

Fusion 图遍历只用当前观测寻找下一候选，但重投影、双线性深度和相对深度误差
始终相对原始 seed 观测计算，与 COLMAP 的 `fused_ref_point` 约束一致。不得把
校验基准改为每一跳的 current point：逐跳都合法的小位移会累积成大空间漂移，
合并相邻但不共面的表面，最终表现为平面网格坑洼和异常长 track。

seed-track 使用 `core/parallel_for` 按图像行带并行，原子 CAS 认领像素，线程局部收集点、track、可见性和误差样本后合并。投影到 source 像素后先检查全局 visited，已认领像素不再重复做反投影、法线和双向深度验证；PINHOLE 路径预计算内外参和相机中心，并以 cosine 阈值代替热路径 `acos`。并发认领可能让少量边界 seed 归属不同，因此点数允许极小非确定性，但几何阈值不变。

多视图一致的错误远端表面不能靠最小 track observation 数过滤。`--Colite.dense_cloud_spatial_bounds_quantile <q>` 为显式鲁棒范围保护：在通过 track 条件的点上按 XYZ 各自裁掉上下 `q` 空间尾部，输出 `fused_clean.ply` 和按原因分类的删除统计；默认 `q=0` 完全关闭。House 使用 `q=0.001` 删除 0.418% 点后，包围盒对角线从约 100.8 恢复到 15.43，接近 COLMAP 的 17.02。该开关不应对包含合法稀疏远景的场景盲目启用。

MVS workspace 可分别控制灰度图和 RGB 图加载。PatchMatch 使用灰度；持久化 Fusion 只解码 RGB，并在没有 RGB 的旧测试/调用方中回退为三通道同灰度。

持久化 Stereo Fusion 的一致性图使用 CSR 连续表示：构建期仍可逐像素追加，
落盘读取时一次批量读取 binary words 并直接生成 offsets/IDs，避免为每个空像素
构造 `std::vector`。depth/normal binary 也直接读入最终数组。融合核心按 worker
复用 track/median 临时缓冲，每像素缓存使用 double XYZ、float normal 和 uint8
RGB。几何过滤后的持久化融合不再重复加载 text cost map。图像对拒绝计数和误差
分布由 `--Colite.fusion_diagnostics` 显式开启；点云、可见性、track 质量和
`fusion_timing.txt` 始终输出。

大图 Fusion 热路径继续使用以下等价优化：CSR offsets 在内存中保持 uint32；
worker 使用按 view 下标的弱引用索引和 4 项强引用热集，无锁复用其他 worker
仍持有的视图，同时不固定驻留全部 dense maps；ImageId 到 view index 使用稠密
查找表；同一投影位置的双线性深度只采样一次。track 的 9 个中位数使用与 COLMAP 百分位实现一致
的 `nth_element`，source 法线的世界变换结果在几何检查和融合点构造之间复用。
持久化 Fusion 不超过 64 个视图时，以 uint64 mask 暂存可见性并直接写出相同的
COLMAP binary 格式，避免每个融合点一次小 vector 分配。默认 180° view gate
不会过滤观测；关闭 `--Colite.fusion_diagnostics` 时不再为全部观测计算仅供诊断的视角，
`fusion_summary.txt` 以 `num_view_angle_tracks 0` 明确标记未采集。

## Poisson Mesher

- 使用仓库内 PoissonRecon，默认随项目启用。
- 对齐 COLMAP 4.0 的 `depth`、`point_weight`、`color`、`trim`、线程和 shallow-tree `fullDepth` 行为。
- 输入必须包含有向点；`color=1` 时保留稠密点云颜色。
- 相同输入和参数下与 COLMAP 4.0 的拓扑、顶点和面积已达到近数值等价。

## Delaunay Mesher

使用 CGAL 3D Delaunay 四面体剖分、相机到点的可见射线、Boost Boykov-Kolmogorov s-t min-cut 和定向边界面提取。已对齐：

- source/sink 与 oriented facet 权重；
- 有符号 facet-cell cosine；
- infinite facet 穿越；
- 固定 seed 的 Fisher-Yates 子采样；
- percentile × factor 长面过滤。

独立命令接受与 COLMAP 一致的 input_type=dense|sparse，默认 dense。
dense 从同一工作区根读取 sparse/、fused.ply、fused.ply.vis；sparse 直接使用 BIN/TXT
模型的注册位姿和点轨迹，按稳定点 ID 顺序转换，拒绝重复/不一致观测。
组合 MVS 默认把 fused.ply/.vis 放在 sparse/ 同级，附加诊断和表面产物仍放 dense/。

修复后方点位于无限四面体时，对包含 CGAL 无限顶点的 facet 求交的问题：无限顶点没有
有效几何坐标，这会让射线容量受内存内容影响。现在只对有限 hull 面求交；
为定位问题而尝试的图割/射线排序已撤回。真实 NAVI 03 的组合、独立、recon_auto
网格/简化/纹理逐字节一致，六次进程重复一致，38 张输入 maps 不变。
证据见 `output/release_0_1_delaunay_20261101/`。共享 dense 输入的 COLMAP 面集合仍略有差异，
sparse 默认抽样顺序也不同，不能宣称逐面等价或已完成扫描 GT 质量验收。

严格共球数据会对插入顺序和浮点扰动敏感。合成真值比较应添加确定性 radial jitter，并同时报告顶点、面集合 Jaccard、面积、边界/非流形边和真值 precision/recall。

## Mesh Simplifier

自研 QEM edge collapse，参数与 COLMAP 4.0 的 target_face_ratio=0.1、max_error=0、
boundary_weight=1000、interpolate_colors=1、num_threads=-1 对齐。使用完整空间 QEM 最优点，
奇异时在端点/中点中选最低代价；开放边界加入垂直于表面的加权约束平面。软约束允许轻微
超出原包围盒，不再把最优点限制到边段。初始化按线程预算并行，quadric 归约与候选排序保持确定性。
颜色使用未量化的浮点中间值，按最优点的边投影插值，最终压到 uint8；关闭插值时选较低代价端点。

保留退化/翻面和完整 link 检查：比较公共邻点及 link 边，防止四面体被折成重复三角形，
并阻止内部边合并不同的边界弧。与 COLMAP 的局部拓扑检查不同，目标比例不保证绝对达到。
ratio=1 保留原属性及孤立顶点；非平凡简化后重新计算法线，非法面索引提前报错。

## Mesh Texturer

独立命令使用标准 `workspace_path`（images/sparse）、网格 input_path 和目录 output_path。
默认写 COLMAP textured PLY：BIN/TXT、float XYZ、逐面三个 UV 对、TextureFile PNG 引用；
UV 使用左下原点。共享 writer 与 reader 支持两种编码，TXT 以 float 往返精度输出。
通用 PLY reader 按声明数值读取未知列表，修复纹理 TXT 的浮点 texcoord 导致三角形丢失。
OBJ/MTL 改为显式扩展；九个标准选项保留 MeshTextureMapping.*，独有选项归入 Colite.texture_*。
视图评分使用 core/parallel，应用并恢复线程预算，固定输入下 1/4 线程产物一致。
真实 COLMAP 双向读写与 UV 无损往返、resume 缺失/截断修复已验证，证据见
`output/release_0_1_texture_20261101/`。NAVI 03 共 226 面中有效 UV 面为 140，COLMAP 为 147；
新旧烘焙像素完全一致，本批没有把该质量差距判为解决。

当前流程：标定视图评分 → 三角形 AABB BVH ray occlusion → 邻域 label smoothing → 同图相邻面 patch → atlas packing → 全局相机曝光偏移 + 局部 seam 顶点偏移场 → UV/颜色烘焙 → 可选 inpaint。

BVH 线段求交排除当前面及共享目标顶点邻面。大网格应先简化，并根据纹理细节
逐级增加 atlas 上限。

BVH 主视图选择将目标端相对容差限制为 0.5%，避免把 1% 范围内所有近端交点
无条件当作表面噪声。配置的完整 `occlusion_relative_tolerance` 只用于受近共面
双邻面支持的孔洞恢复；明显位于目标前方的表面仍拒绝。

最终仍没有可靠相机视图的面默认映射到中性 atlas texel，不再逐面建立 RGB
顶点色 patch，以免遮挡拒绝面形成明显三角纹理块。兼容旧输出时可显式启用
`use_vertex_color_fallback`。

跨视图颜色校正分为两级。第一级求每个相机的常量 RGB 偏移，校正整体曝光；
第二级只在不同视图 patch 的共享边顶点建立带正则的最小二乘残差约束，并在
三角形内部按重心坐标插值局部偏移，从而处理同一对图像在平面不同位置出现的
空间变化色差。House 的 seam 采样中，平均/中位 BGR L2 色差分别下降
23.8%/35.1%，峰值内存基本不变。

该实现依据 Waechter 2014 的全局 seam leveling 能量独立编写，并以
BSD-3-Clause 的 COLMAP 行为作 A/B。OpenMVS 仅在公开 CLI/论文层面对
global/local seam leveling、共面 virtual faces、孔洞闭合和 mesh refinement
进行功能调研；不得复制或改写其 AGPL-3.0 核心源码进入 Colite。

## I/O 与颜色

- 稀疏 `points3D.txt`/PLY 写真实 `Point3D.color`，不再固定白色。
- 稠密 `fused.ply` 使用 binary little-endian PLY，float XYZ/normal 和 uchar RGB；Delaunay 可见性另存 binary。
- COLMAP text/binary 读取保留 RGB；去畸变稀疏模型也保留颜色。
- OpenMVG 需要 `ComputeSfM_DataColor` 后处理输出 `colorized.ply`；其代表视图策略与 Colite/COLMAP 的多观测均值不同。

## 已知差距

1. Texturer 已实现近共面小视图孤岛合并和受拓扑支持的孔洞恢复；全局曝光 +
   局部 seam 顶点场已降低跨视图色差，仍未实现局部窄带 Poisson seam blending。
2. House SfM 的共享 Camera 局部 BA/全模型过滤错误和 guided matching 缺口均已修复。EXIF GPS 现可转换为局部 ENU，并可选用于模型 Sim(3) 对齐和最终全局 BA；无 GPS 的 House 长轨迹差异仍主要来自 verified 匹配图闭环拓扑，而不是位置先验。
3. House GUI High 等价 2400×1597、20 sources、radius 5 配置中，平面单应
   + FP32 ZNCC 将 PatchMatch 从 3537.21 s 降至 772.17 s，比同输入 COLMAP
   1504.87 s 快 48.7%。峰值 RSS 8,968,060 KiB，仍高于 COLMAP，后续重点是
   CUDA workspace 和 host dense-map 生命周期，而非继续牺牲数值覆盖。
4. 同一配置的持久化 Fusion 从 1145.55 s 降至 36.47 s；36 图 cache 容量设为
   36 时仅比 COLMAP 30.79 s 慢 18.4%，输出 2,529,490 个 RGB+normal 点。
   cache 32 会因最后 4 个视图反复淘汰而退化到 126.33 s，因此内存允许时应令
   `image_cache_size` 覆盖活跃视图；默认仍保持有界，避免大数据集无界驻留。
5. Delaunay 需要更多非退化真值场景验证，而不只是与 COLMAP 输出互比。
6. 历史 ASCII double PLY 已替换为 binary little-endian float PLY；外部脚本仍需
   同时支持两种格式以读取旧测试产物。
### 纹理视图连续性与遮挡策略

纹理主视图选择使用 BVH 射线遮挡、投影面积和法向夹角。为避免带噪平面被 1% 端点容差整体误判为可见，主选择的端点噪声带上限为 0.005；配置的完整 `occlusion_relative_tolerance` 仅用于后续孔洞恢复。恢复面必须同时满足：同一相邻视图至少两个边邻面支持、相邻法向夹角不超过约 20°、投影有效，并通过带配置容差的射线遮挡检查。

多数标签平滑后，小于 `view_selection_min_component_size`（默认 64 面）的近共面视图孤岛会在整块候选视图均有效且总投影面积至少保留 50% 时合并。这减少屋顶、地面等平面上的单三角 atlas chart，同时不会跨越屋脊等真实折线。

未选中视图的面默认使用中性 atlas 坐标，不再逐三角创建顶点色 fallback patch；后者容易把遮挡拒绝面显示为明显的三角纹理碎片。如需兼容旧行为，可显式设置 `use_vertex_color_fallback=1`。

## Fusion 候选遍历与法线方向约定

几何过滤已经把 consistency graph 支持不足的像素同步置为无效深度、无效法线和无效代价。持久化 Fusion 不再只沿逐像素 graph 二次限制 track，而是按 MVS source scoring 得到的有序重叠视图列表重新投影，并执行 seed-relative 深度、重投影和法线阈值检查。这与 COLMAP 4.0 默认 Fusion 的重叠图像遍历语义一致；native graph 仍由 PatchMatch 保存并用于几何过滤，核心 Fusion API 也保留显式 graph 模式供测试和特殊调用方使用。

PatchMatch 与 Fusion 的候选数量不再共用一个上限。Fusion 默认独立按共享稀疏点
数排序并检查最多 50 个重叠视图（COLMAP `check_num_images=50` 语义），PatchMatch
继续使用自己的较小 source 集。House High 的 COLMAP maps 回归中，20-view
Colite Fusion 为 2,591,903 点；改为独立 50-view 后为 2,666,592 点，与 COLMAP
自身 2,667,152 仅差 560 点（0.02%）。

COLMAP 默认 photometric PatchMatch 不一定写 consistency graph。读取不到图时必须保留真正的空 `ConsistencyGraph` 并使用 source-view fallback；不能创建“有尺寸但零连接”的图，否则每个有效像素都会被误判为 graph 支持不足。

平面单应代价对法线 `n` 与 `-n` 不敏感，因此 PatchMatch 优化本身不能稳定法线符号。所有 PatchMatch 最终法线在几何过滤、Fusion 和落盘前统一朝向参考相机；持久化 Fusion 加载旧图或外部图时也执行同一幂等规范化。House High 受控实验中，这一修复把 Colite 图经 Colite Fusion 的点数从 2,298,163 提高到 2,386,766；同一 Colite 图经 COLMAP Fusion 为 2,395,492，差距降至 0.36%。

binary dense-map reader 同时接受 Colite 自有格式和 COLMAP 的 `width&height&channels&` 格式。COLMAP normal map 的 payload 是完整 x/y/z 通道平面，读取时必须转换为 Colite 的逐像素 xyz 交错布局；不能把 payload 直接解释为 `Eigen::Vector3f[]`。


## MVS 第二轮等价加速与过滤消融

深度/法线/代价图的轻量读取已内联，仍保留坐标与 vector 边界检查。Fusion 将 seed
投影处的深度采样（包括失败）缓存在当前 seed epoch 内，维持候选深度回退规则；常驻
视图模式并行预载并复用 reference/source，bounded LRU 仍按需读取。预载异常和空结果
会向调用方传播。House 单线程点云与优化前逐字节一致。

相同深度图三轮复测与过滤消融见 旧开发仓库的《第二轮报告》。
基准工具用显式过滤 profile 区分 strict 与 reprojection；放宽过滤未作为默认推荐，
生产默认参数不变。最终纯 NCC 与几何过滤已新增独立逐源路径，见
旧开发仓库的《过滤分离报告》。后续已对齐 NCC likelihood、
HMM 消息/后验阈值与 PatchMatch 源深度最近邻采样，见
旧开发仓库的《对齐复测报告》；扫描调度和假设搜索仍有差异。
覆盖率不能单独用来判定精度。
