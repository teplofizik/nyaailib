# NyaAILib

Крошечные нейросети и слой «психики» для игрушечных обучающих роботов
(ESP32-CAM → Raspberry Pi). Концепция: [docs/concept.md](docs/concept.md).

Статус: **M4** готов — ядро C99 (Dense, Conv2D, DepthwiseConv2D, AvgPool,
активации, Reshape, Concat; affine u8/s8; арена; бэкенды), движок психики
(f32-каналы, блоки, черты, пресеты), сенсорная модель `sensor_affect` (QAT),
зрительная модель `vision_36x24` (YUV 36×24, линия + 3×3 зоны, QAT, 144 552 MAC;
обучена на смеси 2D-сцен и кадров 3D-бассейна),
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
models/vision/        vision_36x24.{c,h}, vision_36x24_spec.npz, metrics.json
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
                              размеры/глубина/цвета стен, прямые/ломаные/кривые
                              линии и позы с уводом курса, метки + метки GT
tools/nya/line_follow.py      вождение по линии: LineFollower (line.present/offset
                              → скорость/поворот) и headless-прогон с метриками
tools/simulate_pool_line.py   CLI-эксперимент вождения по линии + графики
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
камеры от моторов), цвет линии. Управление — виртуальным джойстиком
(вперёд/назад + поворот), кнопками «Вверх/Вниз» (глубина) и сбросом позиции;
программно — `PoolSim.set_control(forward, turn, vertical)` или
`PoolSimSource.set_control(...)` (удобно для команд/ROS2 и генерации датасетов).
API симулятора доступен и отдельно: `from nya.pool_sim import PoolSim, PoolConfig`.

Для обучения зрения из бассейна генерируются датасеты (`tools/nya/pool_dataset.py`):
случайные размеры бассейна и глубина робота, цвета стен/пола/воды, мутность,
шум/размытие, наклон/крен камеры, цвет/толщина/форма линии (прямая, ломаная,
гладкая дуга или S-кривая, иногда без линии), позы робота у линии как по
касательной, так и с уводом курса (как при срезании поворота), и метки.
Аналитические метки (линия: наличие, смещение у нижней контрольной строки
(ближайшее видимое пересечение), цвет; зоны 3×3: видимые метки) учитывают
мутность воды, проекцию на 36×24 и порог различимости. `train_vision_model.py`
по умолчанию смешивает 40% кадров бассейна с 60% старых 2D-сцен
(`--pool-fraction 0..1`), 120 эпох float + 10 QAT и вес цветовой BCE 3.0
(`--color-weight`), а `metrics.json` хранит метрики по доменам отдельно
(`domains.scenes`, `domains.pool`; val бассейна теперь включает кривые и
позы с уводом курса, поэтому его метрики не сравнимы напрямую с прошлой
версией — см. результаты замкнутого контура ниже).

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

Результат на жёлтой линии без меток (seed=1, бассейн 5×7×2.2 м, после
дообучения на кривых): робот проходит 5.49 м из 6.44-м линии за 16.3 с,
боковое отклонение 1.2 см в среднем (2.8 см макс); линия в контрольной зоне
95% кадров (на последних ~0.8 м уходит из неё), детекция `line.present ≥ 0.5`
— 100% видимых кадров, средний `line.present` 0.99, offset MAE 0.043, цвет 97%.
Внимание держится до конца линии и падает на последних ~0.8 м, когда конец
линии перестаёт пересекать нижнюю контрольную строку (контроллер
останавливается). По цветам прямая: чёрная/красная/зелёная/синяя/жёлтая —
5.4–5.5 м (детекция 93–100%, средний p 0.82–0.99); белая хуже — 4.0 м,
детекция 82%. С метками-отвлечениями (`--markers` или чекбокс) точность
смещения падает (MAE 0.30, уход до 54 см, теряет линию на 4.4 м) — это
следующий шаг.

**S-кривая (`--path s` / `--curve`)** — змейка с амплитудой 0.9 м и длиной волны
5.4 м (длина линии 7.83 м, курс меняется примерно от −46° до +46°, робот обязан
поворачивать вправо-влево). После дообучения на кривых на жёлтой линии робот
проходит 6.87 м из 7.83 м за 21.5 с, боковое отклонение 16.3 см в среднем
(31.4 см макс), линия в контрольной зоне 95% кадров, детекция 94% видимых
кадров, средний `line.present` 0.93, уверенно 91%, offset MAE 0.126, цвет 98%;
на апексе на 2–3 м короткая просадка (детекция 68%, `p` 0.71), затем 100% до
7 м; линию теряет за 0.81 м до конца. По цветам на
S-кривой: дистанция 5.5–6.9 м (чёрная/синяя 6.77, жёлтая 6.87, зелёная 6.65,
красная 6.50, белая 5.53), детекция 87–98%, цвет 84–100%; белая по-прежнему
хуже по уходу (до 62 см), у чёрной/синей/зелёной на поворотах уход 45–58 см —
модель всё ещё недооценивает большие смещения на крутых изгибах (сообщает
~0.3–0.4 там, где истинное смещение 0.7+). По сравнению с версией до обучения
на кривых: жёлтая 6.47→6.87 м, `p` 0.83→0.93, offset MAE 0.17→0.126, цвет
83→98%, уход 19.2/40.3→16.3/31.4 см.

Слева — исходный кадр в **реальных цветах** (чистый, без оверлеев; галочка
«Оверлеи на исходном кадре» добавляет рамку 3:2, сетку зон и линию) и «взгляд
модели»: 36×24 YUV с наложенными 3×3 зонами (`interest`/`size`) и положением
линии; снизу — бары аффектов и график истории; справа — выбор источника,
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

# зрительная модель (PyTorch, CPU ~8-9 мин; артефакты в models/vision/)
# по умолчанию 40% кадров — 3D-бассейн (включая кривые), 60% — 2D-сцены;
# 120 эпох float + 10 QAT, вес цветовой BCE 3.0
python tools/train_vision_model.py --device cpu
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
(`24×36×3` байт), выход — 26 байт `u8`: `line.offset` (декод `2v/255-1`),
`line.present`, 6 скоров цвета линии (`black, white, red, green, blue, yellow`),
затем 9 зон `(interest, size)`; `vision.zone{i}.* = out/255` кладутся в
каналы `vision.zone{i}.*` default-психики. Арена — `NYA_MODEL_VISION_36X24_ARENA_BYTES`
(6 048 байт). Полный сквозной пример — в `tests/test_m3_vision.c`.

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
