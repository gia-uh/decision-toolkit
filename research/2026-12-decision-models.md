# Estado del arte de decisores — 11 de diciembre de 2026

Nota de investigación para la incorporación de modelos al catálogo de
`decision-toolkit`. La evaluación inicial fue de metadatos, model cards y
resultados publicados; la verificación final de la fase 1 descargó los pesos
temporalmente, midió paridad/latencia y los eliminó al terminar.

> **Implementación (2026-12-11).** La fase 1 se incorporó al catálogo:
> `decision-2.0-sol-2b` (q4f16 + q8), `decisiontune-1.0` (fp32),
> `frida-decisions` (int8) y la variante `q4f16-mobile` de
> `gliner2.5-decide`. Evidencia: `bench/results/2026-12-11-phase1.json`.

## Resumen ejecutivo

El campo se movió de "un modelo de decisión por familia" a **familias
escalables (0.15B–27B), multimodales y con benchmarks comunes**
(JevBench, Jev Decision Index, JevArena, typed-decisions, fast-decisions,
razvilka). Hay dos mercados que no deben confundirse:

1. **Decisores no generativos**: un encoder (o un decoder con cabeza de
   lectura) devuelve una distribución de probabilidad sobre opciones. Es el
   contrato de `decision-toolkit`.
2. **LLMs "decider" generativos**: producen una etiqueta o un JSON. Son
   competitivos, pero rompen la premisa "sin texto generado, sin parsing" y no
   encajan en el núcleo actual.

**SOTA absoluto** (GPU, sin ONNX): `vllm-sr/d3` (Decision 3.0, 27B) con 66.3 en
Jev Decision Index 0.3.2, y la familia `perplexity-ai/pplx-decider` v1.3
(4B/27B, repositorio privado). No son candidatos para un catálogo CPU/ONNX.

**SOTA open, CPU y con ONNX disponible**:

| Candidato | Por qué | ONNX | Tamaño |
|---|---|---|---:|
| `Decision-2.0-Sol-2B` | 16k de contexto, choice/noul/score, Apache-2.0; 29.5 en Decision Index 0.2.1 y 52.1 en JevArena | sí, grafo completo | 1.05 GB q4f16 |
| `DecisionTune 1.0` | 395M, 29.57 en Decision Index 0.2.1; inglés, choice/noul | sí, grafo completo | 1.51 GB fp32 |
| `FRIDA-Decisions` | 823M, ruso/inglés, choice/noul/score; 0.893 en razvilka y 0.891 int8 | sí, int8 | 1.20 GB |
| `Decision-2.0-Eos-0.8B` | 0.75B, 16k, all types; 53.9 JevArena, 20.1 Decision Index 0.2.1 | sí | 0.42 GB q4f16 |
| `Laya Typed-Decisions` | 421M, 0.766 en typed-decisions; el adaptador `laya` ya existe | sí, fp16 | 0.80 GB |
| `GLiNER2.5-Decide mobile` | variante edge del modelo que ya está en catálogo; 345 MB y Δp ≤ 0.028 | sí | 0.33 GB |

**Recomendación corta**: incorporar primero **Decision-2.0-Sol-2B** (capacidad
general: 16k, los tres tipos), **DecisionTune 1.0** (valor CPU en inglés) y
**FRIDA-Decisions** (ruso/inglés). Añadir **GLiNER2.5-Decide mobile** como
variante edge es un quick win sin adaptador nuevo. **Laya Typed** es fácil pero
redundante con `opendecider-nano` en typed-decisions; solo si se quiere otra
especialidad Laya. **Vela 3.1 pico 150M** y **d3.1-nano** son la siguiente ola,
pero necesitan exportación/adaptador.

## Cómo se evaluó

Gates de admisión del repo (`CONTRIBUTING.md`):

1. licencia comercial limpia;
2. export ONNX público real;
3. contrato de adaptador implementado desde ese export;
4. commit y SHA256 por archivo;
5. paridad medida contra una línea base nombrada;
6. latencia CPU medida en una máquina conocida;
7. model card y comandos de reproducibilidad.

Además se miró: tamaño de descarga, tipos de pregunta, contexto, idiomas,
madurez del proyecto y si el modelo es realmente no generativo.

> **Cuidado con los benchmarks.** Jev Decision Index 0.2.1 y 0.3.x no son
> comparables; JevArena mide otra cosa que Decision Index; typed-decisions,
> fast-decisions y razvilka son suites distintas. Muchos números son del
> vendedor. No se debe ordenar por un número aislado.

## Panorama por familia

### 1. Jev / TypeSafe

- **TypeSafe Jev** (1.13/1.14) es una API comercial, no pesos abiertos. Es la
  referencia contra la que se comparan casi todos los papers/cards.
- **JevBench** (231 tareas) y **Jev Decision Index** son los benchmarks de
  referencia; **JevArena** es la comparación por pares/transferencia humana.
- **JevK5** (`alibiserikbay/JevK5`, `JevK5-Lite`, 2B/4B/9B) es una familia
  generativa/decoder con builds GGUF y algún ONNX (`maxious/JevK5-Lite-onnx`).
  En fast-decisions queda en 57.6%, por debajo de GLiNER2.5-Decide (60.2%).
  **No encaja** en el contrato no generativo actual.

### 2. Laya (Convai Innovations)

- `convaiinnovations/laya` (ModernBERT-large, 421M) y `laya-multilingual`
  (mmBERT-base, 322M) ya están en el catálogo.
- **`laya-typed-decisions`** (2026-12-02, Apache-2.0) es un fine-tune para
  cuatro workflows: agent-trace, customer service, invoices, security. 421M,
  1,024 tokens, choice/score/noul. 0.766 en typed-decisions, 0.213 ECE (sigue
  sobreconfiado; el propio card lo advierte).
- **`laya` 0.5** es otra cosa: un motor con lector LLM congelado, 73k tokens,
  imágenes/audio/video, abstain/conformal. No es un checkpoint ONNX único; es
  un framework. No es incorporable al catálogo tal cual.
- ONNX: `onnx-community/laya-typed-decisions-ONNX` (fp16 804 MB + fp32 1.61 GB)
  y `onnx-community/laya-ONNX` (base English, 512 contexto).
- **Fit**: el adaptador `laya` actual ya soporta el grafo fused con sección
  `laya` en `config.json`. Es la integración más barata. Pero su calidad en
  typed-decisions es inferior a `opendecider-nano` (0.796) que ya está en el
  catálogo; entra como especialista, no como mejora de calidad.

### 3. Julia (Supersonic Labs)

- `Julia-1` (141M, mmBERT-small, 52 locales) está en el catálogo.
- **`Julia-1.5`** (Nov 2026) y **`Julia-2`** (2.14 GB), **`Julia-2-Flash`**
  (658 MB, CPU 0.3–0.6 s en M4), **`Julia-2-Nano`** (15 MB, C para ESP32).
  Julia 2 es multimodal (texto, imagen, audio, vídeo) y usa un runtime propio
  (`julia2`), **no ONNX**. El catálogo es "un motor ONNX"; Julia 2 requeriría un
  runtime nuevo o una exportación ONNX.
- **Fit**: Julia-2-Flash es interesante por tamaño/CPU, pero no cumple el gate
  ONNX. Queda como "watch / runtime alternativo", no como incorporación
  inmediata.

### 4. GLiNER2.5 (Fastino)

- `fastino/GLiNER2.5-Decide` (340M) ya está en el catálogo; 60.2% en
  fast-decisions (17 dominios).
- **`GLiNER2.5-Decide-1B`** (1B, 59.6%) no mejora al 340M; no vale la pena.
- **`GLiNER2.5-multi-Decide`** (287M, multilingüe, 56.7%) es interesante para
  reemplazar/complementar a `laya-multilingual` en clasificación multilingüe.
  No hay ONNX público todavía.
- **`GLiNER2.5-Decide-mobile-ONNX`** (q4f16, 345 MB) es una variante edge del
  mismo 340M; máxima Δp 0.028 contra el original. **Quick win**: se añade como
  variante `edge` sin adaptador nuevo.
- **Fit**: mobile ahora; multi-Decide requiere conversión ONNX.

### 5. OpenDecider (manjunathshiva)

- `opendecider-nano` (395M) está en el catálogo. 0.796 en typed-decisions.
- **`opendecider-small-td`** (4B, 8.9 GiB) y **`small`** (4B) son para 16 GB
  Mac/GPU; CPU "no recomendado". **`medium-td`** (30B MoE, 61 GB) y
  **`large-td`** (160 GB) son multi-GPU. No encajan en CPU.
- No hay ONNX para small/medium/large; solo nano.
- **Fit**: el nano actual sigue siendo la opción CPU. Los grandes son
  referencia de calidad, no catálogo.

### 6. Open-Jev / Jev-shaped

- `open-jev-deberta-v3-large` (435M, Apache-2.0) está en el catálogo; 0.854
  in-domain, 0.690 OOD, ECE 0.022.
- No hay una versión nueva de esta familia. `com-kotobalabs` sigue siendo la
  referencia abierta.
- **Fit**: se queda como está; no hay actualización clara.

### 7. Strands Decider (AWS Strands Agents)

- `strands-decider-2B-hobson-v19` es el que está en el catálogo (ONNX q4f16
  1.05 GB; 719 ms CPU).
- **`v21`** (Nov 2026) es la misma arquitectura con paráfrasis y destilación:
  176/231 JevBench, Brier 0.323, ECE 0.064; mejor calibración que v19, misma
  accuracy. No hay ONNX oficial; hay exports de terceros de la línea v1
  (`qwen3.5-v1-2610`), no de v21.
- **Familia Gemma 4 v2** (`E2B`, `E4B`, `12B`, `26B-A4B`, `31B`, `2611`):
  Apache-2.0, más grandes, sin ONNX. Los E2B/E4B podrían ser interesantes en
  CPU, pero el costo de conversión es alto.
- **Fit**: actualizar a v21 cuando haya ONNX o hacer la conversión; no es un
  modelo nuevo, es una mejora de calibración.

### 8. Decision 2.0 / Decision 3.0 (vLLM Semantic Router)

La familia más relevante para el contrato System One.

- **Decision 2.0**: Kai 0.6B, Eos 0.8B, Sol 2B, Nox 4B, Lux 9B, Vega 27B.
  Apache-2.0, choice/noul/score, sin generación.
  - ONNX completos: Kai (q8 583 MB), Eos (q4f16 420 MB; q8 664 MB), Sol
    (q4f16 1.05 GB; q8 1.72 GB).
  - Evidencia: Sol 29.5 Decision Index 0.2.1 / 52.1 JevArena; Eos 20.1 / 53.9;
    Kai 16.3 / 48.6.
  - El grafo ONNX recibe `input_ids`, `attention_mask`, `answer_pos`,
    `option_pos`; el prompt es `Context / Task type / Question / Options /
    Decision:`. El adaptador es un `strands-decider` con otro renderer y
    `score_bias` opcional. **Muy buen fit.**
- **Decision 3.0**: `d3` (27B, 66.3 en 0.3.2), `d3.1-nano` (2.21B, 62.96 en
  0.3 público), `d3-nano`, `d3-lite`, `d3-edge`, etc. Apache-2.0, multimodales
  (texto/imagen/vídeo), **sin ONNX**. `d3.1-nano` es el mejor 2B del tablero,
  pero requiere conversión y probablemente es caro en CPU.
- **Fit**: **Eos/Sol ahora** (ONNX); **d3.1-nano** como siguiente ola si se
  acepta el costo de conversión/CPU.

### 9. DecisionTune 1.0

- 395M, ModernBERT-large + cabeza lineal, Apache-2.0, inglés, 8,192 tokens,
  choice/noul (no score), ONNX 1.51 GB.
- 29.57 en Decision Index 0.2.1 (segunda semilla 29.13), 25.9 ms de mediana en
  su corrida (el ejemplo de laptop CPU marca 361 ms; hay que medirlo local).
- El motor es un archivo `engine.py` pequeño: `[CLS] question [SEP] [MASK]
  option … [SEP] state [SEP]`, cabeza lineal en las posiciones `[MASK]`,
  softmax sin temperatura. Adaptador nuevo simple.
- **Fit**: excelente valor CPU en inglés; no cubre score ni ruso. Compite con
  Sol/Eos; puede ser el "router barato" del catálogo.

### 10. FRIDA-Decisions (SberAI / ai-forever)

- 823M, T5 encoder, MIT, ruso (71%) e inglés (29%), choice/score/noul/ranking,
  512 tokens de estado, ONNX int8 1.20 GB.
- 0.893 en razvilka (Jev 0.897), 0.891 int8; 0.88 s CPU para 384 tokens y 3
  preguntas; 726/735 decisiones idénticas al modelo GPU.
- Empaqueta opciones en filas (hasta 16 opciones/1,024 tokens), reutiliza el
  estado; el adaptador es más complejo que los actuales.
- **Fit**: cubre el hueco ruso/inglés con licencia MIT y ONNX; el ranking no es
  un primitivo del núcleo, pero choice/noul/score sí.

### 11. Vela 3.1 pico 150M (vLLM SR × KR Labs)

- 153M, Apache-2.0, 15 idiomas (incluye español, italiano, portugués, ruso,
  árabe, hindi, ja/ko/zh), choice/noul/span, hasta 32k en decisiones, 250 ms
  CPU int8 por decisión.
- 47.17 en Decision Index 0.3 público (vs 37.31 de JEV Ettin 150M); 79.0 en
  MASSIVE 13 idiomas.
- ONNX: solo el encoder (`onnx/encoder_q8_xdown.onnx`, 200 MB); las cabezas
  (cosine/tau + MLP en los marcadores `[O]`) están en PyTorch. Para el catálogo
  habría que exportar el grafo completo o reimplementar la lectura.
- **Fit**: altísimo potencial para "tiny multilingual CPU"; no es un quick win.
  Es la siguiente ola si se quiere un modelo 150M multilingüe.

### 12. Perplexity pplx-decider v1.3

- 4B (Flash) y 27B, Apache-2.0, choice/noul/score/locate, 30k tokens, imágenes,
  calibración por temperatura, readout de 255 filas.
- **El repositorio es privado**: requiere token con acceso. No es un modelo
  abierto descargable; no cumple el gate de export público.
- **Fit**: referencia de SOTA; no catalogable mientras siga gated.

### 13. Mapika decider-2b v12 / This-That / Kivok / Migom

- **Mapika `decider-2b` v12**: Qwen3.5-2B, Apache-2.0, 3.8 GB bf16, texto +
  imágenes, 38.17 en una muestra de Decision Index 0.3, JevBench hard 0.595 /
  standard 0.917. **Sin ONNX**; los datos de imagen incluyen subconjuntos
  non-commercial (IconQA, ScienceQA, TQA, RACE), lo que complica el gate de
  licencia limpia. Hold.
- **This-That 1.2** (flock-io): 2B, MIT, adaptado de decider-2b; 0.878 en
  decisiones complejas, 31.4 ms GPU; sin ONNX. Interesante para reglas
  compuestas; conversión pendiente.
- **Kivok 0.3B** (smolnikov): fine-tune de Laya multilingual, ruso, Apache-2.0,
  83.1% en su held-out y ECE 0.013, ~50 ms CPU. Sin ONNX; al ser Laya, la
  conversión/adaptador es relativamente barata. Buen candidato edge ruso.
- **Migom 2B** (smolnikov): decider-2b, ruso, 96.1% track B, 90.0% held-out,
  ECE 0.029; sin ONNX; GPU 0.03 s.
- **Fit**: Kivok/Migom para ruso edge; This-That para reglas; Mapika hold por
  licencia/ONNX.

### 14. Atelier (3SENN) y otros edge

- **Atelier nano**: 54 MB int8 ONNX, ~10 ms CPU, Apache-2.0; pero responde el
  formato propietario de Atelier (preguntas de browser), no el contrato
  genérico System One. **No encaja** sin un adaptador específico.
- **Atelier mini** es Qwen3.5-2B GGUF (no ONNX). **Atelier vision** es SigLIP 2.
- **Fit**: nicho edge/browser; no para el catálogo general.

### 15. Generativos y "System One" LLM

- `JevK5` (2B/4B/9B/Lite), `nexus-syntegra`, `iapp/OpenThai-SystemOne`,
  `startlux-models`, `cstr/Josev`, `dwidlee/systemone-lite`, `LingDT` y la
  mayoría de los `*-SystemOne` son LLMs/decoders que generan la respuesta o un
  JSON. Algunos tienen ONNX o GGUF, pero **no devuelven una distribución
  calibrada por opción** y obligan a parsear. No encajan en el núcleo actual.
- **Fit**: fuera de alcance, salvo que se abra una superficie generativa
  separada.

## Matriz de decisión

| Candidato | Params | Licencia | ONNX | Tipos | Contexto | Evidencia principal | CPU | Fit |
|---|---:|---|---|---|---:|---|---|---|
| `Decision-2.0-Sol-2B` | 1.88B | Apache-2.0 | sí, 1.05 GB q4f16 | choice/noul/score | 16k | 29.5 DI 0.2.1; 52.1 JevArena | por medir | **A** |
| `DecisionTune 1.0` | 395M | Apache-2.0 | sí, 1.51 GB fp32 | choice/noul | 8k | 29.57 DI 0.2.1 | 26–361 ms declarado | **A** |
| `FRIDA-Decisions` | 823M | MIT | sí, 1.20 GB int8 | choice/noul/score (+ranking) | 512 estado | 0.893 razvilka; 0.891 int8 | 0.88 s (6 hilos) | **A** |
| `Decision-2.0-Eos-0.8B` | 0.75B | Apache-2.0 | sí, 0.42 GB q4f16 | choice/noul/score | 16k | 20.1 DI 0.2.1; 53.9 JevArena | por medir | **A-** |
| `Laya Typed-Decisions` | 421M | Apache-2.0 | sí, 0.80 GB fp16 | choice/noul/score | 1k | 0.766 typed-decisions; ECE 0.213 | ~0.5 s estimado | **B+** |
| `GLiNER2.5-Decide mobile` | 340M | Apache-2.0 | sí, 0.33 GB | choice/noul/score | 512 | mismo modelo; Δp ≤ 0.028 | ~0.9 s estimado | **B+** |
| `Vela 3.1 pico 150M` | 153M | Apache-2.0 | encoder 200 MB; cabezas fuera | choice/noul/span | 32k | 47.17 DI 0.3 público | 250 ms int8 | **B** |
| `d3.1-nano` | 2.21B | Apache-2.0 | no | choice/noul/score | 16k | 62.96 DI 0.3 público | GPU 462 ms | **B** |
| `Strands v21` | 2B | Apache-2.0 | no oficial | choice/noul/score | 4k | 176/231 JevBench; ECE 0.064 | ~0.7 s (v19) | **B** |
| `GLiNER2.5 multi-Decide` | 287M | Apache-2.0 | no | choice/noul/score | 512 | 56.7 fast-decisions | por medir | **B** |
| `This-That 1.2` | ~2B | MIT | no | choice/noul/score | ? | 0.878 decisiones complejas | 31 ms GPU | **B** |
| `Kivok 0.3B` | 0.3B | Apache-2.0 | no | choice/noul/score | ? | 83.1% ruso; ECE 0.013 | 50 ms | **B** |
| `Mapika decider-2b` | 2B | Apache-2.0 | no | choice/noul/score | 3.8 GB bf16 | 38.17 DI 0.3 muestra | por medir | **C** |
| `pplx-decider` | 4B/27B | Apache-2.0 (privado) | no | choice/noul/score/locate | 30k | SOTA; gated | GPU | **C** |
| `d3` | 27B | Apache-2.0 | no | choice/noul/score | 262k | 66.3 DI 0.3.2 | GPU | **D** |
| `OpenDecider medium/large` | 30B/160GB | Apache-2.0 | no | choice/noul/score | — | 0.765 / 0.750 general | GPU | **D** |
| `JevK5` | 2B–9B | Apache-2.0 | parcial | generativo | — | 57.6 fast-decisions | GPU/CPU | **D** |
| `Julia 2 Flash` | 658 MB | Apache-2.0 | no (runtime propio) | choice/noul/score | — | ~Julia 2 | 0.3–0.6 s M4 | **C** |
| `Atelier nano` | 54 MB | Apache-2.0 | sí | formato propio | — | 10 ms | 10 ms | **C** |

## Recomendación de incorporación

### Fase 1 — ahora (ONNX completo y adaptador viable)

1. **`Decision-2.0-Sol-2B`** — el mejor general con ONNX: 16k, choice/noul/score,
   Apache-2.0, 1.05 GB q4f16. Nuevo adaptador `decision2` (mismo grafo
   `answer_pos`/`option_pos` que `strands-decider`, otro renderer). Es la
   incorporación de mayor capacidad.
2. **`DecisionTune 1.0`** — el mejor valor CPU en inglés: 395M, 29.57, ONNX
   1.51 GB, adaptador simple. No cubre score; declarar capabilities
   `("choice","noul")`.
3. **`FRIDA-Decisions`** — cubre ruso/inglés con MIT, ONNX int8 y los tres
   tipos. Adaptador más complejo (packing T5), pero es el único que llena ese
   hueco.
4. **`GLiNER2.5-Decide mobile`** — quick win: variante edge del modelo actual,
   345 MB, mismo adaptador, Δp ≤ 0.028.

Si solo se elige uno: **Sol** por capacidad; si el criterio es CPU: **DecisionTune**;
si el criterio es ruso: **FRIDA**.

### Fase 2 — convertir/medir

- **`Vela 3.1 pico 150M`**: exportar el grafo completo (encoder + cabezas) o
  implementar la lectura; es el mejor tiny multilingüe (153M, 250 ms, 15
  idiomas). Alto potencial para el perfil CPU/local-first.
- **`d3.1-nano`**: el mejor 2B del tablero (62.96 en 0.3); exportar ONNX
  text-only y medir CPU. Si el costo es razonable, sería el nuevo techo.
- **`Strands v21`**: actualizar el `strands-decider-2b` actual; mejor Brier/ECE,
  misma accuracy. Requiere ONNX (el actual es v19).
- **`GLiNER2.5-multi-Decide`**: multilingüe 287M, 56.7 fast-decisions; convertir
  a ONNX y comparar con `laya-multilingual`.
- **`Kivok 0.3B`**: ruso edge, 50 ms CPU, base Laya; conversión relativamente
  barata. **`This-That 1.2`**: reglas compuestas, MIT; conversión.

### Fase 3 — observar

- **`Julia 2 Flash`**: buen tamaño/CPU, pero runtime propio; no encaja en "un
  motor ONNX" sin un runtime nuevo.
- **`Mapika decider-2b`**: calidad alta, pero sin ONNX y con datos de imagen
  non-commercial; hold.
- **`pplx-decider`**: SOTA, pero repo privado/gated; no catalogable.
- **`d3` 27B**: referencia SOTA; GPU, fuera del catálogo CPU.
- **`OpenDecider medium/large`**: GPU 61/160 GB; fuera.
- **`JevK5` y LLMs System One**: generativos; fuera del contrato actual.

## Plan de verificación local

Para cada candidato de fase 1:

1. Fijar revisión y SHA256; añadir `Variant` con `files` y `extra_files`.
2. Implementar el adaptador y validar roles con `validate_adapter_files`.
3. Descargar en una caché temporal y ejecutar `dtk models verify`.
4. Paridad contra la referencia publicada (fixtures del card o PyTorch) en un
   conjunto fijo: top-1 y max |Δp|.
5. Latencia CPU p50/p95 tras warmup, 4 hilos, máquina conocida.
6. Añadir model card, caso de `bench/suites`, docs y changelog.
7. Solo entonces mover a `CATALOG`; si falla, dejar en `research/`.

**Disco**: cada candidato pesa 0.4–1.6 GB; la fase 1 completa requiere ~4–6 GB
de descarga. El disco está al 97% (34 GB libres), así que conviene limpiar o
autorizar explícitamente las descargas antes de empezar.

## Fuentes principales (Hugging Face, consultadas 2026-12-11)

- `vllm-sr/Decision-2.0-Sol-2B`, `vllm-sr/Decision-2.0-Eos-0.8B`,
  `vllm-sr/Decision-2.0-Kai-0.6B`, `vllm-sr/d3`, `vllm-sr/d3.1-nano`,
  `vllm-sr/vela3.1-pico-150m`
- `onnx-community/Decision-2.0-Sol-2B-ONNX`,
  `onnx-community/Decision-2.0-Eos-0.8B-ONNX`,
  `onnx-community/Decision-2.0-Kai-0.6B-ONNX`
- `decision-tune/decisiontune-1.0`
- `ai-forever/FRIDA-Decisions`
- `convaiinnovations/laya-typed-decisions`,
  `onnx-community/laya-typed-decisions-ONNX`
- `onnx-community/GLiNER2.5-Decide-mobile-ONNX`
- `fastino/GLiNER2.5-Decide`, `fastino/GLiNER2.5-multi-Decide`,
  `fastino/GLiNER2.5-Decide-1B`
- `StrandsAgents/strands-decider-2B-hobson-v21`,
  `StrandsAgents/strands-decider-E2B-gemma4-v2-2611`
- `manjunathshiva/opendecider-nano`, `opendecider-small-td`,
  `opendecider-medium-td`, `opendecider-large-td`
- `com-kotobalabs/open-jev-deberta-v3-large`
- `Mapika/decider-2b`, `flock-io/this-that-model-1.2`,
  `smolnikov/kivok-0.3b`, `smolnikov/migom-2b`
- `perplexity-ai/pplx-decider-flash-v1.3`,
  `perplexity-ai/pplx-decider-v1.3`
- `3SENN/atelier-decisions`
- `SupersonicLabs/Julia-2`, `Julia-2-Flash`, `Julia-2-Nano`, `Julia-1.5`
- Benchmarks: `JevBench/jevbench`, `AAATK/jevarena-runs`,
  `LocalLLaMA/typed-decisions`, `fastino/fast-decisions`,
  `artemsnegirev/razvilka`, `limberc/this-that-complex-decisions`
