# Гибридная визуальная локализация DROID-SLAM

Режим `hybrid` использует монокулярный online frontend DROID-SLAM и motion-only
trajectory filler для позы каждого обработанного кадра. Отдельный CPU-процесс
сопоставляет изображение с готовой `.pth` картой и независимо оценивает позы PnP.
Карта создаётся заранее существующими средствами RGB-D/DROID и открывается для
чтения. Обученные веса `droid.pth` загружаются до начала обработки кадров,
CUDA требуется только для DROID и выбранных режимов визуализации.

## Запуск Romanov на ноутбуке (ROS 2 Jazzy)

Из корня DROID-SLAM в активированной среде проекта (`.venv` с установленными
PyTorch/CUDA, lietorch и droid_backends) сначала собрать ROS-пакет, затем запустить
ноду. Готовая RGB-D карта D435 находится в `outputs/drone_2026_12_17`.
Воспроизведение использует `CameraInfo` из bag, созданный при конвертации
из `input/romanov_1/calibration.txt`.

```bash
source /opt/ros/jazzy/setup.bash
export DROID_SLAM_ROOT="$PWD"
export DROID_SLAM_PYTHON="$PWD/.venv/bin/python"
export ROS_DOMAIN_ID=86 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
# CUDA toolkit, установленный в данном checkout ноутбука.
export CUDA_HOME="$PWD/.cuda/cuda-12.6"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
colcon --log-base ros/log build --base-paths ros/droid_slam --build-base ros/build --install-base ros/install
source ros/install/setup.bash
ros2 launch droid_slam localization.launch.py \
  params_file:="$PWD/input/romanov_1/localization.yaml" \
  map_path:="$PWD/outputs/drone_2026_12_17/reconstruction.pth" \
  tracking_backend:=hybrid \
  max_tracking_gap:=1.5 \
  output_dir:="$(mktemp -d "$PWD/outputs/romanov_hybrid_XXXXXX")" \
  show_gui:=false show_preview:=false
```

Скопировать `DROID_SLAM_ROOT`, `DROID_SLAM_PYTHON` и ROS domain во все терминалы.
После сообщения `WAITING_IMAGE: waiting_for_camera` запустить bag, например:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=86 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 bag play input/romanov_1/mono_middle \
  --clock 100 --rate 0.25 --delay 5 \
  --qos-profile-overrides-path input/romanov_1/playback_qos.yaml
```

Для `mono_slow` выберите соответствующий каталог. Для просмотра в 3D можно
включить `show_gui:=true show_preview:=true`; наличие дисплея и ресурсов GPU
необходимо. `ros2 topic echo /droid_slam/status` показывает диагностические
данные. `/droid_slam/pose` и TF `droid_map` → `romanov_camera_optical_frame`
публикуются только для свежей валидной позы при положительном `scale_to_meters`
(у Romanov метрическая RGB-D карта, в профиле задано 1.0). Указанный TF
описывает оптическую камеру, X вправо, Y вниз, Z вперёд.

`max_tracking_gap:=1.5` здесь допускает измеренный разрыв между обработанными
кадрами при дорогостоящей инициализации frontend. Штатный порог Romanov 0,5 с
может запускать повторный прогрев и сброс. Срок свежести публикации из профиля
остаётся 0,3 с. Просроченный кадр после вычисления не увеличивает допустимый
возраст позы и сам по себе не сбрасывает непрерывную одометрию. Такой кадр
может оставаться исторической опорой для PnP в пределах `history_seconds`
и `verification_seconds`, с собственным номером и временем. Текущая поза
публикуется только при соблюдении срока свежести. Порог разрыва
подбирается для вычислительной среды. Если источник превысит его, начнётся
новая последовательность DROID и потребуется новая привязка. Стендовое
воспроизведение `--rate 0.25` сохраняет исходные времена измерения, меняя лишь
темп подачи кадров. Для проверки реального темпа используйте `--rate 1`.
При 1× задержки native вычисления на ноутбуке могут превышать бюджет 0,3 с,
из-за чего часть текущих поз отбрасывается.

## Прямой вход

```bash
.venv/bin/python live_localize.py \
  --map /path/to/reconstruction.pth \
  --video /path/to/recording.mp4 \
  --calib /path/to/actual_camera_calibration.txt \
  --tracking-backend hybrid --max-tracking-gap 1.5 \
  --output outputs/live_hybrid
```

Для камеры вместо видео используйте `--camera 0` или адрес потока. Нужна
калибровка конкретного профиля камеры и ориентации кадра. `--droid-weights PATH`
и `--droid-buffer N` задают модель и конечный объём графа (по умолчанию
корневой `droid.pth`, 128 кадров). Аналогичные ROS параметры `droid_weights`,
`droid_buffer`. Режим `lk` доступен в обоих входах и остаётся стандартным.

## Совмещение и проверка

В текущем поколении DROID для каждой независимой геометрической опоры хранятся
центр и поворот камеры в одометрической и картографической системах, исходный
номер и время кадра. Ответ PnP привязывается к точному кадру запроса,
включая запаздывающие результаты. Для преобразования центров используется
`c_map = s A c_odom + b`, поворотов `R_map_camera = A R_odom_camera`. Масштаб `s`
положителен и определяется по переносу между минимум тремя независимыми опорами.

Проверки сходства включают:

- угол перестройки ориентаций до 8°, ортонормальную матрицу `A` с определителем +1;
- ненулевую базу в одометрии ≥ 0,0001 внутренних единиц и в карте ≥ 1,5% медианной
  глубины сцены по соответствиям PnP, минимум две наблюдаемые пары трёх опор;
- косинус направления переноса ≥ 0,90, расхождение длин наблюдаемой пары ≤ 30%;
- остаток центра ≤ минимума из 6% медианной глубины и 18% пространственной базы;
- для обновления найденного совмещения: согласование новой опоры с текущим
  (угол ≤ 12°, центр ≤ 6% глубины), также контроль изменения центра текущего кадра
  ≤ 6% глубины при запоздалой коррекции. Параметры PnP и опциональный пространственный
  поиск из штатного профиля сохраняются.

Неподвижность или вращение на месте могут не дать наблюдаемого масштаба. Для
первой привязки необходимо движение с поступательной составляющей. При
противоречивой опоре, исчерпании буфера, разрыве времени, смене камеры или
калибровки привязка к карте восстанавливается по новым согласованным опорам.
Без свежей проверенной опоры в пределах `verification_seconds` поза карты
недействительна. Увеличение этого интервала повышает допустимую длительность
дрейфа между геометрическими проверками.

## Журналы

`poses.jsonl` и `latest_pose.json` содержат число и время текущего кадра,
`method=droid_odometry`, поколение `odometry_generation`, `anchor_frame_id`,
`anchor_stamp_ns`, `anchor_method`, `anchor_reprojection_error_px`, масштаб
`odometry_scale_to_map` и `tracking_stats` со счётчиками native track/keyframes/
filled/failures/resets и приёма/отбрасывания картографических привязок.
`inliers=0`, `matches=0`, `reprojection_error_px=null` обозначают текущую
одометрическую позу без соответствий PnP. В CSV ошибка оставляется пустой,
в итоговом отчёте медианы рассчитываются только по измеренным ошибкам.
При `valid=false` координаты и quaternion в JSON равны `null`.
`poses.jsonl` отражает состояние вычисления, ROS `status` дополнительно
контролирует deadline непосредственно в момент публикации PoseStamped/TF.
Для оценки фактической ROS публикации нужно записывать реальные топики.

Позы в журналах имеют единицы карты и quaternion `xyzw`, ROS `header.stamp`
сохраняет точный исходный timestamp изображения. Только PoseStamped/TF
применяют `scale_to_meters` к центру. Масштаб одометрии, определенный по PnP,
не заменяет эту настройку карты. Без внешнего ground truth эти данные
позволяют проверить согласование карты и одометрии, покрытие, задержки и
публикацию, но не абсолютную точность траектории.
