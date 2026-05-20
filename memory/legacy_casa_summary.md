# 旧 CASA 历史总结

本文件只记录重新开始之前的 CASA 历史经验。当前 active 实验从 `CASA-v1` 开始，主账本是 `memory/experiment_ledger.md`。

## 当前状态

用户说明：之前基于 CASA 做过一些实验，有些在 Casa-v1 上效果略不好，继续优化后可能出现代码堆积，后面又可能重开 Casa-v2。当前希望重新开始，但保留历史经验，避免重复踩坑。

## 已知历史结论

目前没有足够结构化的旧实验结果，因此不把旧结果作为 active baseline 或 accepted conclusion。

待补充：

- 旧 `Casa-v1` 的方法定义；
- 旧 `Casa-v1` 的关键实验、代码改动和结果；
- 哪些结果只是略差；
- 哪些结果显示方法方向完全不对；
- 旧 `Casa-v2` 是从哪个 commit / 机制重开的；
- 哪些经验仍然可信；
- 哪些代码或 eval 口径可能有错误。

## 使用规则

- 不要把旧 Casa-v1 / Casa-v2 名称直接复用为新实验 ID。
- 旧实验只作为背景，不自动进入新 `experiment_ledger.md`。
- 如果要引用旧结果，必须说明可信度、来源路径、代码版本和 eval 口径。
- 如果旧实验能解释当前失败，应更新 `memory/known_failure_modes.md`。
