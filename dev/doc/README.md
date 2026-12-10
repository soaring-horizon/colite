# Colite 开发文档

- [开发与验证规范](development_guide.md)
- [Windows 构建、测试与发布](windows_development.md)
- [项目学习指南](project_learning_guide_zh-CN.md)和[模块实现说明](module_implementation.md)
- [SfM 参考数据和评估方法](sfm_reference_datasets.md)
- [发布版架构](../../docs/architecture_and_pipeline.md)、[命令行](../../docs/cli_reference.md)和[桌面操作](../../docs/desktop_user_guide.md)

开发工具位于 [`dev/script/`](../script)。在仓库根目录运行 `python dev/script/benchmark_mapper_colmap.py --help` 或 `python dev/script/benchmark_mvs_colmap.py --help` 查看输入和输出参数。COLMAP 对照实验需要单独构建或安装的 COLMAP 可执行文件。使用 GNU `time` 的场景计时在 Linux 或 WSL 中运行。

开发工具的回归用例位于 [`dev/test/`](../test)。启用 `COLITE_BUILD_TESTS` 并完成配置后，可用 `ctest --test-dir <build-dir> -L development --output-on-failure` 运行。

从本仓库根目录运行构建、测试和打包。`dev/data/` 保存本地照片，`dev/references/` 保存参考源码，`dev/output/` 保存 SDK、构建目录、安装目录、运行结果及发布候选包。这三个目录由 Git 忽略。编译器等系统工具链由本机提供。

本地对照工具从 `dev/references/` 读取参考源码，参考程序独立构建到 `dev/output/`。迁移前的日志保存在 `dev/output/`，日志中的原始路径是当时运行的记录。Windows 包中的用户文档和互通工具由根目录的安装清单决定。
