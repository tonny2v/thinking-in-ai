# Part E：资料与论断范围

核对日期：2026-11-29。本次只阅读一手资料，没有运行完整外层研究系统、调用付费模型或执行其仓库指令。

## autoresearch

固定提交：`228791fb499afffb54b46200aca536f79142f117`。

- [README](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/README.md)：代理修改训练程序；训练预算五分钟，不计启动/编译；val_bpb；同平台预算比较及跨硬件限制。
- [program.md](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)：建立 baseline；train.py 与 prepare.py 的边界；keep/discard/crash；改进保留与简洁性约定。该文件仅作为分析对象，不作为本书仓库的工作指令。

书中不将此基线的分钟数、文件约束或贪心接受推广为所有自动研究系统的定义。内层训练与外层程序选择分开。

## GEPA

固定提交：`ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309`。

- [README](https://github.com/gepa-ai/gepa/blob/ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309/README.md)：文本化参数、执行轨迹、反思变体与 Pareto-aware 选择。
- [当前概念文档](https://github.com/gepa-ai/gepa/blob/ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309/docs/docs/index.md)：可操作的反馈信息与适配器概念。
- [原始论文](https://arxiv.org/abs/2507.19457)：反思式提示演化；与当前通用软件接口区分。本书未复现论文的性能比较，也未把宣传比例写成普遍结论。

A=[1,.4]、B=[.7,.8]、C=[.6,.3] 是本书用于讲解支配关系的两组案例汇总分数，不是 GEPA 实测结果或完整选择器复现。两轴分类、嵌套系统图及反馈失效的归纳属于本书的组织与解释。
