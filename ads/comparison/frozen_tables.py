"""按封存时的行列顺序和数值精度核对 CSV，忽略 gzip 容器元数据。"""

import gzip


def verify_table(path, table):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as stream:
        if table.to_csv(index=False) != stream.read():
            raise ValueError(f"复算结果与冻结表不一致 {path}")


def report_table(path, table, *, verify):
    if verify:
        verify_table(path, table)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
