# Case Técnico Data Science, iFood: Targeting de Ofertas

Solução para o case técnico de Data Science do iFood: um pipeline que limpa e
unifica os dados históricos de clientes, ofertas e transações, treina um
modelo que estima a propensão de cada cliente responder a cada oferta, e usa
essa propensão para **auxiliar** (não decidir sozinho) qual oferta enviar,
expondo o ranking completo das 10 ofertas por cliente em vez de só a
"vencedora", e projeta o impacto de negócio de diferentes formas de usar
esse ranking.

## Estrutura do repositório

```
ifood-case/
├── data/
│   ├── raw/                        # offers.json, profile.json, transactions.json (não versionados, ver "Dados")
│   └── processed/                  # Parquet + model.joblib gerados pelos notebooks (não versionado)
├── notebooks/
│   ├── 1_data_processing.ipynb     # PySpark: limpeza + dataset unificado
│   └── 2_modeling.ipynb            # pandas + scikit-learn + XGBoost: modelo + impacto de negócio
├── presentation/
│   ├── slides.md                   # fonte da apresentação (Markdown → Beamer)
│   ├── slides.pdf                  # deck compilado (5 slides, versionado)
│   └── charts/                     # PNGs usados nos slides (gerados por src/presentation_charts.py)
├── src/
│   ├── data_cleaning.py            # limpeza dos 3 datasets brutos (Spark)
│   ├── offer_matching.py           # reconstrução de jornadas + features comportamentais (Spark)
│   ├── viz_style.py                # paleta/estilo compartilhado dos gráficos (notebooks)
│   └── presentation_charts.py      # gera os PNGs de presentation/charts/ a partir dos dados reais
├── pyproject.toml / uv.lock        # dependências Python (gerenciadas com uv)
├── requirements.txt                # snapshot exportado do uv, para quem não usa uv
└── README.md
```

## Dados

Os arquivos brutos já estão em `data/raw/` neste ambiente. Caso precise
buscá-los novamente (ambiente novo, ou após o `.gitignore` excluí-los de um
clone), baixe e extraia o pacote indicado no case:

```bash
curl -O https://data-architect-test-source.s3.sa-east-1.amazonaws.com/ds-technical-evaluation-data.tar.gz
tar -xzf ds-technical-evaluation-data.tar.gz -C data/raw/
```

`data/raw/` e `data/processed/` estão no `.gitignore` propositalmente, os
dados são grandes (transactions.json ~56 MB) e reproduzíveis a partir do link
acima, então mantemos o repositório leve.

## Setup (usando [uv](https://docs.astral.sh/uv/))

```bash
uv sync                    # cria/atualiza .venv com todas as dependências
uv run jupyter lab         # abre o Jupyter Lab dentro do ambiente do projeto
```

Sem `uv`, use `requirements.txt` com `pip` em um ambiente Python 3.12:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

PySpark requer Java (testado com OpenJDK 17) instalado e disponível no `PATH`.

## Como executar

Rode os notebooks em ordem, o segundo depende dos arquivos Parquet gerados
pelo primeiro:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/1_data_processing.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/2_modeling.ipynb
```

Ou abra-os interativamente com `uv run jupyter lab` e execute célula a célula.

- **`1_data_processing.ipynb`** (PySpark): limpa `offers.json`, `profile.json`
  e `transactions.json`; reconstrói a jornada recebido→visto→completado de
  cada envio de oferta; rotula sucesso/insucesso; calcula features
  comportamentais sem data leakage; salva `data/processed/*.parquet`.
- **`2_modeling.ipynb`** (pandas + scikit-learn + XGBoost + Optuna): treina
  um classificador de propensão, otimiza seus hiperparâmetros com validação
  cruzada agrupada dentro dos 85% de desenvolvimento (split 85/15 por
  cliente, objetivo log-loss, espaço de busca enxuto para iteração rápida),
  compara contra um baseline de regressão logística, inclui uma análise
  SHAP, e monta o ranking completo das 10 ofertas por cliente, demonstrando
  várias formas de usá-lo: recomendação por valor esperado (Top-1),
  alcance reduzido com maior profundidade (Top-20%), cota mínima de um
  tipo de oferta, e quebra de impacto por segmento.

Cada notebook documenta, em células markdown, todas as premissas assumidas
ao longo do processo; a análise completa (EDA, justificativas de metodologia,
SHAP, simulação de impacto e limitações) vive nos próprios notebooks, e a
leitura de negócio está em `presentation/slides.pdf`.

## Apresentação

`presentation/slides.pdf` (5 slides, para lideranças de negócio) já vem
compilado e versionado, dá para abrir direto, sem instalar nada. A fonte é
`presentation/slides.md` (Markdown puro), compilada para Beamer/PDF via
[Pandoc](https://pandoc.org/) + [Tectonic](https://tectonic-typesetting.github.io/)
(motor LaTeX auto-contido, sem precisar instalar uma distribuição TeX
completa). Só é necessário reinstalar o toolchain se for **regenerar** o PDF:

```bash
# binários estáticos, sem sudo, mesma versão usada para gerar o slides.pdf deste repo
curl -sL -o /tmp/pandoc.tar.gz https://github.com/jgm/pandoc/releases/download/3.10/pandoc-3.10-linux-amd64.tar.gz
curl -sL -o /tmp/tectonic.tar.gz "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.16.9/tectonic-0.16.9-x86_64-unknown-linux-gnu.tar.gz"
tar -xzf /tmp/pandoc.tar.gz -C /tmp && cp /tmp/pandoc-3.10/bin/pandoc ~/.local/bin/
tar -xzf /tmp/tectonic.tar.gz -C /tmp && cp /tmp/tectonic ~/.local/bin/
```

Depois de editar os dados/modelo, regenere os gráficos e o PDF com:

```bash
uv run python -m src.presentation_charts        # regenera presentation/charts/*.png a partir dos dados reais
cd presentation && pandoc slides.md -t beamer -o slides.pdf --pdf-engine=tectonic
```

`src/presentation_charts.py` recalcula os números direto de
`data/processed/*.parquet` e `model.joblib` (mesmo split/seed do notebook 2),
então o deck nunca fica dessincronizado dos resultados do notebook de
modelagem.

## Modelo em resumo

Detalhes completos (EDA, premissas, justificativas, SHAP, simulação de
impacto e limitações) estão nos notebooks; aqui fica só o essencial para
situar quem chega ao repositório.

**Alvo (`offer_success`)**, definido no notebook 1: para `bogo`/`discount`,
o cliente visualizou a oferta **e** completou a compra dentro da janela de
validade; para `informational` (sem evento de conclusão), visualizou **e**
fez uma transação dentro da janela.

**Features** (25 no total, dataset unificado do notebook 1, todas calculadas
apenas com o que era observável no momento do envio):

| Grupo | Features |
|---|---|
| Oferta | `offer_type`, `min_value`, `discount_value`, `duration_days`, `has_email/mobile/social/web`, `generosity_ratio` |
| Cliente (demografia) | `age`, `gender`, `credit_card_limit`, `is_missing_demographics`, `tenure_days` |
| Compra prévia | `prior_transaction_count`, `prior_total_spend`, `prior_avg_transaction_value`, `days_since_last_transaction` |
| Encaixe oferta × cliente | `stretch_ratio` (`min_value` relativo ao ticket médio do cliente) |
| Histórico com ofertas | `prior_offers_received_count`, `prior_view_rate`, `prior_offer_success_rate`, `has_prior_offer_history`, `days_since_last_offer_received`, `last_offer_outcome` |

**Split de treino**: 85/15 desenvolvimento/teste **por cliente**
(`GroupShuffleSplit`, o mesmo `account_id` nunca aparece nos dois lados);
hiperparâmetros otimizados com Optuna sobre GroupKFold cross-validation
(3 folds, também por cliente) dentro dos 85%, objetivo log-loss; modelo
final retreinado nos 85% completos; teste usado uma única vez, na avaliação
final.

**Métricas no conjunto de teste**:

| Modelo | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.757 | 0.626 | 0.5567 | 0.1882 |
| **XGBoost (Optuna + CV)** | **0.811** | **0.695** | **0.5029** | **0.1682** |
