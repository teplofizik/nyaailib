# NyaAILib

Крошечные нейросети и слой «психики» для игрушечных обучающих роботов
(ESP32-CAM → Raspberry Pi). Концепция: [docs/concept.md](docs/concept.md).

Статус: **M4** готов — ядро C99 (Dense, Conv2D, DepthwiseConv2D, AvgPool,
активации, Reshape, Concat; affine u8/s8; арена; бэкенды), движок психики
(f32-каналы, блоки, черты, пресеты), сенсорная модель `sensor_affect` (QAT),
зрительная модель `vision_36x24` (YUV 36×24, линия + 3×3 зоны + кольца/ворота,
QAT, 167 272 MAC; обучена на 2D-сценах и кадрах 3D-бассейна с кривыми, разными
фонами и кольцами),
default-психика с 6 пресетами характера, синтетические сценарии/рендерер,
симуляторы с графиками и прошивка ESP32-CAM (`platform/esp32cam`, PlatformIO
ESP-IDF 5.5: RGB565 → 36×24 YUV → модели → психика → JSON в UART + Wi-Fi
UDP-поток кадров для тестового стенда). Прошивка проверена на AI-Thinker
ESP32-CAM (OV3660): Flash ~931 КБ (с Wi-Fi), статическая RAM ~52 КБ,
~10–11 FPS при `NYA_LOOP_HZ=10` (vision ≈ 23 мс, capture ≈ 3 мс, psyche ≈ 1 мс),
Wi-Fi UDP-поток реальных кадров 160×120 RGB565 доходит до стенда на ~6.5 кадров/с.
Есть десктопный **тестовый стенд** (`tools/nya_bench.py`): изображение, видео,
USB-камера, URL-поток или ESP32 по Wi-Fi — видно реальный кадр, что видит
модель (36×24 YUV + зоны/линия), аффекты, график истории и живой конструктор
характера (пресеты + ползунки черт).

## Что где лежит

```
include/nya/          публичные заголовки C-ядра и психики
src/core/             ядро: тензоры, модель, арена, reference-операции
src/psyche/           движок психики (блоки, каналы, черты, пресеты)
models/sensor/        sensor_affect.{c,h}, sensor_affect_spec.npz, metrics.json
models/psyche/        default_psyche.{c,h}
models/vision/        vision_36x24.{c,h}, vision_36x24_spec.npz,
                      vision_36x24_stage1_spec.npz, metrics.json,
                      vision_72x48.{c,h}, vision_72x48_spec.npz,
                      vision_72x48_metrics.json (Raspberry Pi)
tools/nya/            Python-пакет: quant, compiler, graph_model, export_c,
                      psyche, model_io, sensor_teacher, vision, scenes,
                      scenarios, pipeline
tools/train_sensor_model.py   обучение сенсорной сети (PyTorch, QAT)
tools/train_vision_model.py   обучение зрительной модели (PyTorch, QAT)
tools/default_psyche.py       исходник default-психики и пресетов
tools/build_default_psyche.py сборка models/psyche/*
tools/simulate.py             сенсорные сценарии, сводка, PNG-графики
tools/simulate_vision.py      демо зрения: линия + приближение → психика
tools/nya_bench.py            тестовый стенд (PyQt6): фото/видео/USB/URL/ESP32/3D-бассейн
tools/nya/bench.py            ядро стенда: препроцессинг, ModelSession, источники,
                              UDP-протокол ESP32
tools/nya/pool_sim.py         3D-симулятор подводного бассейна (ray-cast рендер,
                              линия/метки, мутность воды, шум, тряска, управление)
tools/nya/pool_dataset.py     генератор обучающих кадров из бассейна: случайные
                              размеры/глубина, цвета и материалы фона (плитка,
                              гладкий, полосы, кирпич), прямые/ломаные/кривые
                              линии и позы с уводом курса, метки + метки GT
tools/nya/line_follow.py      вождение по линии: LineFollower (line.present/offset
                              → скорость/поворот; target-color/coasting) и headless-прогон
tools/simulate_pool_line.py   CLI-эксперимент вождения по линии + графики
tools/nya/multiline.py        мультилинии: 2-3 пересекающиеся цветные линии и
                              цвето-селективный offset на контрольной строке YUV
tools/simulate_pool_multiline.py  CLI: пройти каждую из 2-3 пересекающихся линий отдельно
tools/nya/marker_approach.py  путь к метке: MarkerApproacher (зоны → руль/ход,
                              стоп когда метка большая и fear ≥ порога)
tools/simulate_pool_marker.py CLI-эксперимент «заметить метку → плыть → испугаться
                              и остановиться» + графики/сравнение пресетов
tools/nya/ring_pass.py        ассист «в кольцо»: RingPasser (кольцо/зоны → руль и
                              ход; commit сквозь кольцо) и headless-прогон
tools/simulate_pool_ring.py   CLI-эксперимент прохода кольца/слалома + графики
platform/esp32cam/            прошивка ESP32-CAM (PlatformIO/ESP-IDF): src/main.c,
                              nya_camera/nya_image/nya_sensors/nya_wifi,
                              components/nyailib, README
tools/gen_m1_fixture.py / gen_m2_fixture.py / gen_m3_fixture.py / gen_m4_fixture.py
                      генераторы golden-фикстур
tests/                C-тесты (core, golden, psyche, m2_pipeline, m3_vision,
                      m4_adapter)
tools/tests/          pytest-тесты
docs/concept.md       концепция
```

## Сборка и тесты

Нужны CMake ≥ 3.16, компилятор C99, Python ≥ 3.10 с `numpy`, `pytest`
(для обучения и графиков — `torch`, `matplotlib`).

```powershell
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=gcc -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

CTest запускает:
- `core` — юнит-тесты ядра (`tests/test_core.c`);
- `fixture` — golden-векторы Dense/активаций (M1);
- `psyche` — все блоки психики, включая NN- и custom-блок (showcase, M2);
- `m2_pipeline` — сквозной прогон `sensor_affect → каналы → default_psyche`
  на golden-векторах сценариев + проверка влияния пресетов;
- `m3_vision` — побитово-точные golden-кадры для `vision_36x24` и сквозной
  прогон `vision → зоны → default_psyche`;
- `m4_adapter` — host-проверка адаптера ESP32-CAM: RGB565→36×24 YUV
  (bit-exact) и упаковка сенсоров;
- `python` — `pytest tools` (квантизация, компиляторы и графовые операции,
  психика, сенсорная и зрительная модели, рендерер, сценарии, CLI-графики,
  ядро тестового стенда, 3D-бассейн и GUI smoke-тесты).

## Симулятор

```powershell
# сводка по всем сценариям (neutral)
python tools/simulate.py

# конкретный сценарий и характер
python tools/simulate.py --scenario looming_habituation --preset brave

# PNG-графики всех сценариев + сравнение пресетов
python tools/simulate.py --plot-dir sim_out --compare-presets

# зрение: примеры линий и «наклейка приближается → страх» (PNG в sim_out/vision_demo)
python tools/simulate_vision.py
```

## Тестовый стенд

`tools/nya_bench.py` (нужны `PyQt6`, `opencv-python`, `numpy`; в этом окружении
всё есть):

```powershell
python tools\nya_bench.py --image scene.jpg
python tools\nya_bench.py --video clip.avi
python tools\nya_bench.py --camera 0
python tools\nya_bench.py --url http://192.168.1.50:81/stream
python tools\nya_bench.py --esp32 192.168.1.197:3333   # ESP32-CAM в той же LAN
python tools\nya_bench.py --pool                        # 3D-бассейн (симулятор)
```

**3D-бассейн (`--pool`)** — отдельный программный источник кадров: подводный
робот с камерой в прямоугольном бассейне (ray-cast по коробке, 160×120 RGB,
~22 мс/кадр). На полу цветная линия постоянной физической толщины (уходит
вдаль при движении над ней), на полу и стенах — круглые/квадратные метки.
В панели источника настраивается: видимость воды (мутность/туман), шум камеры,
наклон камеры, ширина/длина/глубина бассейна, тряска робота (покачивание
камеры от моторов), цвет и форма линии, материал фона (плитка / гладкий /
полосы / кирпичная кладка) и контраст узора. Управление — виртуальным джойстиком
(вперёд/назад + поворот), кнопками «Вверх/Вниз» (глубина) и сбросом позиции;
программно — `PoolSim.set_control(forward, turn, vertical)` или
`PoolSimSource.set_control(...)` (удобно для команд/ROS2 и генерации датасетов).
API симулятора доступен и отдельно: `from nya.pool_sim import PoolSim, PoolConfig`.

Для обучения зрения из бассейна генерируются датасеты (`tools/nya/pool_dataset.py`):
случайные размеры бассейна и глубина робота, цвета и материалы фона (плитка,
гладкий, полосы, кирпичная кладка; `background_style`/`wall_style` могут
отличаться у пола и стен, контраст узора 0.25–1.25, размер 0.18–0.95 м),
мутность, шум/размытие, наклон/крен камеры, цвет/толщина/форма линии
(прямая, ломаная, гладкая дуга или S-кривая), позы робота у линии как по
касательной, так и с уводом курса, вертикальные кольца/ворота (1–2 шт.,
радиус 0.28–0.72 м, толщина 0.08–0.16 м, 7 цветов; 72% поз «смотрят» на
кольцо с разной дистанции/смещения) и 0–7 меток. Аналитические метки:
линия (наличие, смещение у нижней контрольной строки — ближайшее видимое
пересечение, цвет), зоны 3×3 (`interest`/`size`), кольцо (`ring.present`,
центр `dx`/`dy` в [-1,1], видимый внешний радиус / полуширина кадра).
`train_vision_model.py` смешивает 40% кадров бассейна с 60% старых 2D-сцен,
12 000 train / 1 200 val, 60 эпох float + 8 QAT; warm-start `--init-from auto`
от `models/vision/vision_36x24_stage1_spec.npz` (модель до колец/фонов), вес
цветовой BCE 3.0, вес MSE геометрии кольца 4.0. `metrics.json` хранит метрики
по доменам (`domains.scenes`, `domains.pool`); pool-val теперь смещён в сторону
колец/фонов, поэтому его line-метрики не сравнимы с прошлыми версиями напрямую.
Текущее качество: overall line present 0.822, color 0.742, offset MAE 0.238;
зоны 0.950 (precision 0.772 / recall 0.797); кольцо: presence 0.903,
dx MAE 0.334, dy MAE 0.251, radius MAE 0.112; overall MAE 0.100. 2D-сцены:
present 0.921, color 0.950, offset 0.147, зоны 0.975, кольцо absent 1.000,
overall 0.079. Бассейн: present 0.674, color 0.351, offset 0.408, зоны 0.912,
кольцо presence 0.757, dx 0.334, dy 0.251, radius 0.112, overall 0.131.
Кольцо хорошо детектируется (на чистой сцене 0.85–0.97), но геометрия
(центр/радиус) пока грубая — для прохода используется комбинация зон и
ring.dx + commit по «кольцо заполнило кадр».

**Вождение по линии (`--auto-line`)** — модель сама рулит роботом в бассейне:
`line.present` задаёт скорость, `line.offset` — поворот (`nya.line_follow.LineFollower`,
П-регулятор с мёртвой зоной и сглаживанием смещения, остановка при потере
линии). В стенде включите «Авто по линии (модель рулит роботом)»; чекбокс
«Метки-отвлечения» выключает метки, оставляя только линию. Те же опыты без GUI:

```powershell
python tools\simulate_pool_line.py --color yellow           # только линия + графики в sim_out/
python tools\simulate_pool_line.py --color all --no-plot    # сводка по всем 6 цветам
python tools\simulate_pool_line.py --color yellow --path s  # S-кривая (змейка), заставляет рулить
python tools\simulate_pool_line.py --color yellow --markers # с метками-отвлечениями
```

В стенде форма линии переключается в списке «Форма линии: прямая / S-кривая
(змейка)»; для запуска сразу с кривой: `python tools\nya_bench.py --pool
--auto-line --curve --no-markers` (робот ставится на начало линии по касательной
и едет по кривой).

Результат на жёлтой линии без меток (seed=1, плитка, после fine-tune с
кольцами): прямая — 5.46 м из 6.44-м линии за 17.6 с, боковое отклонение
2.5 см в среднем (11.8 см макс), детекция `line.present ≥ 0.5` — 100%,
средний `line.present` 0.98, offset MAE 0.055, цвет 96%; S-кривая — 6.85 м
из 7.83-м за 19.3 с, отклонение 29.3/68.9 см, детекция 100%, средний `p`
0.95, offset MAE 0.246, цвет 98%. Внимание держится до конца линии и падает
на последних ~0.8 м, когда конец линии уходит из нижней контрольной строки.
Добавление головы кольца немного ухудшило боковой уход на S-кривой (было
16/31 см) и line-метрики pool-домена (val сместился в сторону колец), но
вождение по прямой и кривой сохранилось. CLI: `--path s`, `--background
tiles|plain|stripes|bricks`, `--markers` (метки-отвлечения).

**Две-три пересекающиеся линии — пройти каждую отдельно.** На полу рисуются
2–3 цветные линии (`PoolConfig.lines: tuple[PoolLine, ...]`), пересекающиеся
в центре бассейна; робот для каждой целевой линии ставится на её начало
(`place_on_line`) и должен провести её через перекрёсток, не перескакивая на
чужие линии:

```powershell
python tools\simulate_pool_multiline.py --lines 3 --background tiles
python tools\simulate_pool_multiline.py --lines 2 --vision-spec models/vision/vision_72x48_spec.npz
python tools\simulate_color_head.py --task multi --lines 3 --background tiles
python tools\simulate_color_head.py --task single --path straight --color all
```

**Три варианта восприятия линии (что выбрать):**

| Вариант | Где | Плюсы | Минусы |
|---|---|---|---|
| Штатная модель `vision_36x24/72x48` (30 выходов, C) | `models/vision/vision_*` | Готова к прошивке ESP32/RPi, квантованный C, даёт линию + 6 цветов + 3×3 зоны + кольцо; одна линия любого цвета, зоны, кольца, психика | Одна `line`-голова: на 2–3 пересекающихся линиях путает цвет (0.16–0.66) и offset (MAE 0.15–0.20); 167k/653k MAC; контракт фиксирован 30 выходов |
| Классический цвето-селективный детектор | `nya.multiline.detect_color_line_offset` | На мультилиниях самый точный: offset MAE 0.003–0.011, детекция 93–100%, 0 MAC и не нужен тренинг; 3/3 линии на всех 4 фонах | Только Python/NumPy (в C-прошивку не вынесен), нужен известный `target_color`, эвристика на медиану строки/палитру, не даёт per-color вероятностей и не обучается |
| Опциональная per-color нейроголова `color_head_36x24` | `models/vision/color_head_36x24.npz`, `tools/nya/color_head.py` | Одна крошечная модель (524 параметра, 24 384 MAC, NumPy-инференс) выдаёт 6× presence + 6× offset; работает и на одиночной линии всех 6 цветов без подсказки цвета (argmax), и на мультилиниях; 3/3 мультилинии и 6/6 одиночных прямых на tiles/plain | Не в контракте 30-выходной модели/C-прошивке; на мультилиниях уступает классическому селектору (offset MAE 0.021–0.024, детекция 97–98% против 0.003–0.011/93–100%); S-кривая на границе (боковой уход 25.6–26.7 см); только 36×24, обучается PyTorch-скриптом |

Одиночная `line`-голова штатной нейросети (`line.offset` + цвет) на разноцветных
линиях путается: цвет 0.16–0.66, offset MAE 0.15–0.20, поэтому в мультилинейном
эксперименте руль использует лёгкий **цвето-селективный детектор**
(`nya.multiline.detect_color_line_offset`): на нижней контрольной строке
модельного YUV он вычитает медианный фон строки, сопоставляет отклонение с
палитрой 6 цветов линий и возвращает взвешенный offset нужного цвета; нейросеть
по-прежнему крутит психику/аффекты в цикле. На перекрёстке целевая линия может
кратковременно перекрываться другой — `LineFollowerConfig(lost_grace=0.7)`
продолжает идти прямо ~0.7 с до восстановления линии. Результат (плитка,
seed=1): **пройдены все 3/3 линии** — жёлтая 5.22/6.02 м, красная 5.20/5.99 м,
синяя 5.18/5.99 м (линия уходит из нижней строки за ~0.8 м до торца, покрытие
86–87%), боковое отклонение 0.0–0.6 см в среднем (макс 0–3.7 см), детекция
93–100%, offset MAE 0.003–0.011, цвет 93–100%; то же на фонах
plain/stripes/bricks. Графики: `sim_out/multiline_follow.png`,
`sim_out/multiline_follow_frames.png`. Пробовали и per-color нейроголову (dense
24/48 → 6 presence + spatial attention conv 12→6 + softmax/softargmax;
+0.3–2.7 тыс. MAC, +0.2–1.0 тыс. параметров): на мультилиниях offset MAE
оставался ~0.4–0.5, presence recall ~0.2 — для сцены «достаточно нормально»
не хватило, поэтому голову и эксперимент откатил; в `pool_dataset` остался
только опциональный `multi_line_prob` и правило меток `line_label_rule="center"`
как задел. Опциональная per-color голова `color_head_36x24` добавлена в
репозиторий отдельным артефактом (не меняя контракт 30-выходной модели):
`1×1 conv 3→32` по YUV → ReLU → `max` по строкам 20–22 → на каждый цвет
колоночный `softmax`-attention (температура 2) с soft-argmax по X, а presence
берётся attention-пулингом колоночных признаков (`att @ col` → linear) — так
тонкие белая/зелёная/чёрная линии не теряются за максимумом фона. 524
параметра, 24 384 MAC. Обучена на смеси 50% мультилиний (2–3 линии
жёлтый/красный/синий) и 50% одиночных линий всех 6 цветов по фонам
tiles/plain/stripes/bricks (1600 train / 400 val, 2200 шагов, `pos_weight=2`).
Валидация: offset MAE **0.031**, presence acc **0.980** (P 0.956 / R 0.967);
одиночные линии — offset MAE 0.016, recall 0.979, цвет 0.995; мультилинии —
offset MAE 0.038, recall 0.961. В замкнутом контуре (seed=1): одиночная прямая
все 6 цветов — **6/6 PASS** на tiles и plain (покрытие 84–85%, боковое 0 см,
детекция 87–94%, offset MAE 0.018–0.040, цвет 87–94% при argmax-выборе);
мультилинии — **3/3 PASS** (покрытие 85%, боковое 0 см, offset MAE 0.021–0.024,
цвет 97–98%); S-кривая — покрытие 86%, но боковое 25.6–26.7 см (на границе
критерия 25 см, сопоставимо со штатной моделью 24–43 см). Запуск:
`python tools\train_color_head.py --device cpu`, демо/оценка:
`python tools\simulate_color_head.py --task both`, тесты:
`tools/tests/test_color_head.py`. В прошивку/C-рантайм голова пока не
экспортирована — это отдельный Python/NumPy-вариант для сравнения и
дальнейшего переноса в C при необходимости.

**Плыть к метке и испугаться (`--auto-marker`)** — в бассейне остаётся одна
целевая метка (красный круг 1 м на дальней стене, линия выключена). Модель
замечает её по зонам (`zone_interest`/`zone_size`), рулит по горизонтальному
центроиду зон и плывёт вперёд; когда метка становится большой (≥ 9% кадра) и
`fear` психики от looming превышает порог 0.25 — контроллер фиксирует остановку
(латч: страх после остановки спадает, но робот не возобновляет движение). Если
страх не дошёл до порога (смелый), срабатывает предел размера — 24% кадра.
В стенде галочка «Авто к метке (страшно → стоп)» (взаимоисключается с авто по
линии) сама ставит одну метку, убирает линию и ставит робота на старт; «Сброс
позиции робота» повторяет попытку. CLI-опыт и графики:

```powershell
python tools\simulate_pool_marker.py                          # neutral
python tools\simulate_pool_marker.py --presets compare        # coward, neutral, brave
python tools\nya_bench.py --pool --auto-marker --preset coward
```

Результат (плитка, seed=1, порог страха 0.25, «большая» ≥ 9% кадра, предел 24%):
метка замечается с первого кадра (interest 0.88–0.96, видна 100% кадров), все
пресеты плывут к ней по центроиду зон; **трусливый** останавливается на 5.7 с
за 1.16 м до края метки (1.53 м до стены, метка 13.5% кадра, `fear` 0.29);
**нейтральный** — на 6.5 с, зазор 0.86 м (1.23 м до стены, 19.9% кадра, `fear`
0.27); **смелый** — на 6.9 с, зазор 0.71 м (1.08 м до стены, 25.4% кадра,
остановлен пределом размера при `fear` 0.25). После стопа страх у трусливого
спадает 0.29→0.22, но робот стоит — остановка зафиксирована. Графики:
`sim_out/marker_approach_compare.png`, кадры — `..._frames.png`.

**Ассист «в кольцо» (`--auto-ring`)** — в бассейне одно вертикальное оранжевое
кольцо (внутренний радиус 0.62 м, полоса 0.12 м; центр на высоте камеры, чуть
правее — x=+0.45 м, y=+0.8 м), камера наклонена на 12°, линия и метки убраны.
Зрение (новые выходы `ring.present`, `ring.dx`, `ring.dy`, `ring.radius` +
зоны) замечает кольцо, руль ведёт по смеси горизонтального центроида зон и
`ring.dx`, робот плывёт вперёд; когда кольцо заполняет обзор (покрытие зон
сначала растёт, потом обваливается) — контроллер фиксирует руль и проходит
кольцо прямо. В стенде галочка «Авто в кольцо (центр → пройти)», флаг
`--auto-ring`:

```powershell
python tools\simulate_pool_ring.py                  # одно кольцо + графики
python tools\simulate_pool_ring.py --slalom         # разреженный слалом: 2 кольца через 2.5 м в 10-м бассейне
python tools\nya_bench.py --pool --auto-ring
```

Результат (плитка, seed=1): кольцо замечено с первого кадра (видно 93% кадров),
пересечение плоскости кольца на 9.5 с, **смещение от центра 0.00 м, зазор до
края отверстия +0.61 м** (отверстие r=0.62) — прошёл точно через центр; тот же
контроллер проходит 10/10 проверенных случаев (4 материала фона, кольцо со
смещением x от −0.55 до +0.70 м, seed 1–3; минимальный зазор 0.15 м на
x=−0.55).

**Разреженный слалом** (`--slalom`): два кольца (r=0.58 м) в бассейне 10 м,
интервал **2.5 м** (K1 x=+0.50, y=−0.95; K2 x=−0.55, y=+1.55) — у робота есть
место довернуть между кольцами. Результат (seed=1): кольцо видно 100% кадров,
**пройдено 2/2 за 15.8 с**: K1 на 8.1 с (зазор до края +0.09 м), K2 на 15.8 с
(зазор +0.26 м, смещение от центра 0.32 м). Кольца можно разреживать дальше:
`--slalom-count`, `--slalom-spacing`, `--pool-length`. Три кольца
(`--slalom-count 3 --pool-length 13`, кольца радиусом 0.75 м, интервал 2.5 м)
пока нестабильны: 3/3 на seed 1–2, но 1/3 на seed 3. Попытка улучшить геометрию
кольцевой головы (сбалансированная выборка «кольцо крупно/средне/мелко» +
`ring_weight 10`, 16 000 кадров) не помогла — на контрольной сцене смещение
`dx` стало даже смещённым, проход одного кольца ухудшился. Вторая попытка —
более широкая голова кольца (6 каналов по колонкам/строкам, hidden 20):
179 336 MAC (+7%), арена те же 6 048 байт, 14 154 параметра; валидационные
`ring.dx/dy` улучшились (0.334→0.266, 0.251→0.190), радиус стал реагировать на
дистанцию (0.34→0.54 при истинных 0.31→0.76), но в замкнутом контуре одиночное
кольцо прошло с зазором 0.24 м вместо 0.61 м, а разреженный слалом 2 кольца —
1/2; выигрыша в надёжности нет, поэтому модель откачена к прежней (167 272 MAC).
Голова по-прежнему уверенно отвечает «вижу кольцо», а центр/радиус оценивает
грубо. Попытка заменить регрессию центра на дешёвый **soft-argmax** (2-D/1-D,
бит-в-бит Python/C; прототип C-опа и модели откачен вместе с экспериментом)
выигрыша не дала: тепловые карты на признаках stride-2 (170–191k MAC) и
1-D attention по колонкам/строкам (167.5k MAC) улучшали валидационные `dx/dy`
лишь до 0.27–0.30/0.23–0.26, но на контрольной сцене `dx` оставался почти
константой, а замкнутый контур — как у прежней модели (одиночное кольцо +0.61 м,
слалом 2/2, три кольца 3/2/1 по seed 1–3). Тепловая карта на полном разрешении
24×36 прямо из YUV (183 656 MAC, арена 12 960 Б) тоже не помогла: на 36×24
тонкая полоса кольца (толщина ~0.12 м при радиусе ~0.6 м) на дистанции 2–3 м
размывается до ~1 пикселя и смешивается с фоном; даже отдельная более крупная
CNN, обученная только на кольцах, упирается в `dx` ~0.29 при константном
предсказании ~0.35. То есть предел — вход 36×24 и данные, а не ёмкость головы;
для точной локализации нужно поднимать разрешение (например, 72×48), что
стоит ~4× MAC и уже сильно бьёт по производительности ESP32-CAM.

**Модель для Raspberry Pi `vision_72x48`:** та же архитектура и все 30 выходов
(линия + 3×3 зоны + кольцо/ворота), вход **72×48** (`--width 72 --height 48`):
**653 248 MAC (~3.9×)**, арена **24 192 Б**, 22 002 параметра. Обучена на полной
смеси 40% pool / 60% 2D-сцены (12 000/60 эпох float, 8 QAT, render 160×120),
2D-рендерер теперь тоже поддерживает произвольное разрешение; для артефакта
дополнительно 8 эпох fine-tune с `ring_weight 10`, lr 2e-4 / QAT 2e-5.
Метрики (360 val, bit-exact): line present/color/offset **0.850 / 0.786 / 0.240**,
зоны **0.952** (precision 0.760 / recall 0.822), кольцо present **0.928**,
`dx/dy/radius` **0.351 / 0.225 / 0.130**, overall **0.095** — по всем головам
сопоставимо или лучше 36×24-модели (у неё overall 0.100, ring present 0.903).
В симуляторе: одно кольцо +0.15 м; 2 кольца 2/2 (+0.03/+0.16 м); 3 кольца —
3/3 на seed 1, но пока нестабильно на seed 2–3 (как и у 36×24); метки
(трусливый/нейтральный/смелый стоп на 5.6/5.9/7.2 с), линия и зоны работают
(прямая 4.65 м, цвет 0.79 против 5.13 м / 0.83 у 36×24). Запуск с RPi-моделью:
`python tools/simulate_pool_ring.py --slalom --slalom-count 3 --pool-length 13 --vision-spec models/vision/vision_72x48_spec.npz`
(аналогичный `--vision-spec` есть у `simulate_pool_line.py` и
`simulate_pool_marker.py`).

Графики: `sim_out/ring_pass_single.png`, `ring_pass_slalom.png`, кадры —
`..._frames.png`; в оверлеях стенда кольцо рисуется окружностью.

Слева — исходный кадр в **реальных цветах** (чистый, без оверлеев; галочка
«Оверлеи на исходном кадре» добавляет рамку 3:2, сетку зон и линию) и «взгляд
модели»: 36×24 YUV с наложенными 3×3 зонами (`interest`/`size`), линией и
кольцом; снизу — бары аффектов и график истории; справа — выбор источника,
пресет характера и ползунки 4 черт (меняются на лету, сразу видно влияние на
страх/боль/интерес).
Для ESP32 по Wi-Fi (`nya_wifi` в прошивке): плата подключается к `Nyahaha5`
(одна сеть с ПК), шлёт реальный RGB565-кадр 160×120 (MSB-first, как отдаёт
esp32-camera/OV3660) + свои результаты по UDP; стенд сам делает
кроп/масштаб/YUV и прогон модели, показывает реальные цвета и
`vision host/device: совпадает` (побитовая сверка). Если сеть недоступна, у
платы есть опциональный softAP (`-DNYA_WIFI_ENABLE_AP=1`).

CTest `m4_adapter` проверяет адаптер прошивки, а `pytest tools/tests/test_bench.py`
— препроцессинг, протокол, сессию модели/характер, источники и GUI smoke-тест.

`simulate_vision.py` рендерит детерминированные сцены, печатает предсказания
(наличие/смещение/цвет линии, зоны) и строит `line_examples.png`,
`looming_demo.png`, `looming_frames.png`.

**Цветовой детектор (яркость + RGB + зоны внимания).** `tools/nya/color.py`
и C-ядро `include/nya/color.h` / `src/core/color.c` считают по модельному YUV
без нейросети и без динамической памяти: `brightness` (средняя яркость
0..1), `saturation` (2·|mean Cb,Cr offset| в 0..1), нормализованный `rgb`
(максимум компоненты = 1, серый = 1,1,1; умножить на яркость — приблизительный
абсолютный RGB), `coverage` (доля пикселей с сильным хромом ≥ 0.35) и `valid`
(порог насыщенности: 0.40 для кадра, 0.25 для зоны). Кадровый детектор берёт
среднее по всему кадру (срабатывает на цветной фонарь/заливку), зонный —
3×3 зоны со взвешиванием хрома к насыщенным пикселям, чтобы цветная метка
подкрашивала свою зону на цветном фоне воды. Результат кладётся в опциональные
каналы `vision.color.*` и `vision.zone{i}.color.*` (bench/pipeline), в
`ModelSession` — `frame_color` / `zone_colors`. Демо:
`python tools\simulate_color.py` (график `sim_out/color_detector.png` и
примеры: серый кадр, красный фонарь, жёлтая наклейка, жёлтая метка в
бассейне); тесты — `tools/tests/test_color.py` и `test_color_detector` в
`tests/test_core.c`.

Сценарии: `calm`, `cold_drain` (с пропаданием датчика температуры),
`overheat`, `shake_and_tip`, `impact`, `freefall`, `looming_habituation`
(приближение → страх, привыкание → падение интереса, новизна).
Пресеты: `neutral`, `brave`, `coward`, `curious`, `sensitive`, `stoic`.

## Пересборка артефактов

```powershell
# default-психика (быстро, без torch)
python tools/build_default_psyche.py

# сенсорная модель (PyTorch, CPU ~45 с; артефакты в models/sensor/)
python tools/train_sensor_model.py --device cpu

# зрительная модель (PyTorch, CPU ~5-6 мин; артефакты в models/vision/)
# fine-tune от models/vision/vision_36x24_stage1_spec.npz на смеси 40% бассейн
# (кривые, фоны, кольца) / 60% 2D-сцены; 60 эпох float + 8 QAT, вес цвета 3.0,
# вес геометрии кольца 4.0; --init-from none — обучение с нуля
python tools/train_vision_model.py --device cpu

# вариант для Raspberry Pi (72x48, все 30 выходов, смесь 40% pool / 60% 2D-сцены):
python tools/train_vision_model.py --width 72 --height 48 --render-width 160 --render-height 120 --init-from models/vision/vision_36x24_spec.npz
# (для shipped vision_72x48 артефакта затем 8 эпох fine-tune: --epochs-float 8 --epochs-qat 8
#  --lr-float 2e-4 --lr-qat 2e-5 --ring-weight 10 --init-from models/vision/vision_72x48_spec.npz)

# опциональная per-color голова (PyTorch, CPU ~2.5 мин; artifacts в models/vision/):
python tools/train_color_head.py --device cpu --train-samples 1600 --val-samples 400 --multi-line-fraction 0.5 --steps 2200 --seed 3 --pos-weight 2.0 --hidden 32
```

`models/sensor/sensor_affect_spec.npz` — квантованная спецификация без
зависимости от PyTorch (`nya.model_io` + `nya.compile_model` +
`nya.emit_c_model`); `models/vision/vision_36x24_spec.npz` — графовая
спецификация (`nya.graph_model.load_graph_model` + `compile_graph` +
`nya.write_c_model`). Тесты проверяют, что сгенерированные файлы в `models/`
не устарели относительно Python-исходников и что качество моделей выше
пороговых значений из `metrics.json`.

## Мини-пример на C (психика)

```c
#include "nya/nya.h"
#include "default_psyche.h"          /* сгенерирован из tools/default_psyche.py */

float state[NYA_PSYCHE_DEFAULT_PSYCHE_STATE_COUNT];
float ch[NYA_PSYCHE_DEFAULT_PSYCHE_CHANNEL_COUNT];

nya_psyche_init(&nya_psyche_default_psyche, state, ch);
nya_psyche_apply_preset(&nya_psyche_default_psyche, ch,
                        &nya_psyche_default_psyche_presets[NYA_PSYCHE_DEFAULT_PSYCHE_PRESET_BRAVE]);

/* каждый тик: заполнить входные каналы (сенсоры, raw.*, зоны зрения) ... */
ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_SENSOR_ENERGY] = energy;
ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_RAW_TILT] = tilt;
nya_psyche_step(&nya_psyche_default_psyche, state, ch, 0.05f, NULL, NULL, 0u);

float fear = ch[NYA_PSYCHE_DEFAULT_PSYCHE_CH_FEAR];
```

Сенсорная модель запускается через `nya_model_run` (см. `tests/test_m2_pipeline.c`):
вход — 14 байт `u8` (7 значений + 7 масок на сетке 1/255), выход — 5 байт
`u8`, де-квантизуются в `[0,1]` и кладутся в каналы `sensor.*`.

Зрительная модель (`tests/test_m3_vision.c`): вход — буфер `Y, Cb, Cr`
(`24×36×3` байт), выход — 30 байт `u8`: `line.offset` (декод `2v/255-1`),
`line.present`, 6 скоров цвета линии (`black, white, red, green, blue, yellow`),
затем 9 зон `(interest, size)`, затем 4 выхода кольца: `ring.present`,
`ring.dx` (`2v/255-1`), `ring.dy` (`2v/255-1`), `ring.radius` (видимый внешний
радиус / полуширина кадра); `vision.zone{i}.* = out/255` кладутся в каналы
`vision.zone{i}.*` default-психики. Арена — `NYA_MODEL_VISION_36X24_ARENA_BYTES`
(6 048 байт), 167 272 MAC. Полный сквозной пример — в `tests/test_m3_vision.c`.

## Прошивка ESP32-CAM

`platform/esp32cam/` — отдельный проект PlatformIO (ESP-IDF 5.5, AI-Thinker
ESP32-CAM, пины/камера взяты из `NyaAIPhyToolset/firmware/esp32`). Камера
отдаёт RGB565 QQVGA, адаптер кропит до 3:2, усредняет до 36×24 YUV, запускает
`vision_36x24` и `sensor_affect`, шагает default-психику и печатает JSON-строки
`NYA {...}` в UART 115200 (~5 Гц). Подробности, формат JSON, пресеты и
подключение датчиков — в [platform/esp32cam/README.md](platform/esp32cam/README.md).

```powershell
$pio = "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe"
cd platform\esp32cam
& $pio run -e esp32cam              # сборка (проверено: Flash ~350 КБ, RAM 31 КБ)
& $pio run -e esp32cam -t upload    # прошивка на плату
& $pio run -e esp32cam -t monitor   # UART 115200
```
