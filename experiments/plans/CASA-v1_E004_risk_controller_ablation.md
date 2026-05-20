# CASA-v1_E004：enhanced risk controller ablation

## 状态

```text
deferred
```

## Hypothesis

在 CASA-default layer 有可解释 signal 后，单独消融 enhanced risk controller 可判断各组件贡献。

## Deferred Components

- `Omega_B`；
- `log1p` vs raw risk；
- local vs global allocated layer budget；
- strict branch vs denominator-plus-epsilon implementation check；
- CASA-full oracle if feasible。

## 进入条件

```text
CASA-v1_E003 has interpretable positive or mixed signal.
```

## 禁止事项

不要在 E000/E001/E002/E003 之前执行。不要把这些组件写成 CASA core。
