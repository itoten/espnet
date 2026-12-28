# Pooled EEG datasets: singlem recipe

Pretrains SingLEM on nine datasets of its paper together. The recipe holds no
data code: `conf/training.yaml` lists the `dataset` packages of the nine
recipes, and `DataOrganizer` joins them.

| recipe | content | people | EEG channels |
|---|---|---|---|
| `egs3/openbmi/singlem` | motor imagery, ERP, SSVEP | 54 | 62 |
| `egs3/getzmann2024/singlem` | rest | 608 | 64 |
| `egs3/wang2022/singlem` | rest and cognitive states | 60 | 61 |
| `egs3/eegmmidb/singlem` | motor execution and imagery | 109 | 64 |
| `egs3/boas/singlem` | sleep | 100 | 2 and 6 |
| `egs3/wei2024/singlem` | sleep | 29 | 83 |
| `egs3/pavlov2022/singlem` | rest, digit span | 65 | 63 |
| `egs3/iwama2023/singlem` | motor-imagery BCI | 30 | 128 |
| `egs3/hinss2023/singlem` | rest, vigilance, workload | 29 | 62 and 63 |

Every piece counts once an epoch, whatever its dataset; the paper does not say how
its datasets were mixed.

## Usage

Set the source and output variables of each dataset (see its README), then:

```bash
. ./path.sh
python run.py --stages create_dataset --training_config conf/training.yaml
python run.py --stages train --training_config conf/training.yaml
```

`create_dataset` skips the datasets already built.
