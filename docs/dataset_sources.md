# Sources of the images in the Mixed domains dataset

48 images, eight from each of six unrelated image domains. They are here to
show that the app and its assistance do not assume one kind of image.

Every image comes from the Roboflow 100 benchmark, each of whose datasets is
published under the Creative Commons Attribution 4.0 licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/), stated on each dataset's page
linked below. They were downloaded from the benchmark's copy on Hugging Face
(https://huggingface.co/datasets/Francesco), which mirrors it dataset by
dataset.

**Only the image files were taken.** The annotations in the exported dataset
were drawn by hand in this app; none of the source datasets' own labels were
imported. The labels listed per domain are the ones defined in the app, which
do not have to match the source dataset's class names. The "objects" column
counts the objects the source dataset marks in that image, and is given only
so an image can be traced back to it.

## Citation

Ciaglia, F., Zuppichini, F. S., Guerrie, P., McQuade, M. and Solawetz, J.
(2022). *Roboflow 100: A Rich, Multi-Domain Object Detection Benchmark*.
arXiv:2211.13523. https://github.com/roboflow/roboflow-100-benchmark

## Domains

### Microscopy (blood smear)
Source dataset: [bccd-ouzjz](https://universe.roboflow.com/roboflow-100/bccd-ouzjz), CC BY 4.0. Labels used in the app: Red blood cell, White blood cell, Platelet.

| File | Source split | Image id in source | Objects |
|---|---|---|---|
| `microscopy_01.jpg` | test | 7 | 14 |
| `microscopy_02.jpg` | test | 62 | 13 |
| `microscopy_03.jpg` | test | 59 | 14 |
| `microscopy_04.jpg` | test | 36 | 14 |
| `microscopy_05.jpg` | test | 65 | 10 |
| `microscopy_06.jpg` | test | 9 | 14 |
| `microscopy_07.jpg` | test | 41 | 14 |
| `microscopy_08.jpg` | test | 55 | 9 |

### Pharmacy
Source dataset: [pills-sxdht](https://universe.roboflow.com/roboflow-100/pills-sxdht), CC BY 4.0. Labels used in the app: Pill.

| File | Source split | Image id in source | Objects |
|---|---|---|---|
| `pills_01.jpg` | test | 47 | 1 |
| `pills_02.jpg` | test | 31 | 1 |
| `pills_03.jpg` | test | 71 | 1 |
| `pills_04.jpg` | test | 49 | 1 |
| `pills_05.jpg` | test | 1 | 1 |
| `pills_06.jpg` | test | 61 | 1 |
| `pills_07.jpg` | test | 88 | 1 |
| `pills_08.jpg` | test | 32 | 1 |

### Retail products
Source dataset: [soda-bottles](https://universe.roboflow.com/roboflow-100/soda-bottles), CC BY 4.0. Labels used in the app: Coca-Cola bottle, Fanta bottle, Sprite bottle.

| File | Source split | Image id in source | Objects |
|---|---|---|---|
| `bottles_01.jpg` | test | 257 | 13 |
| `bottles_02.jpg` | test | 171 | 6 |
| `bottles_03.jpg` | test | 380 | 15 |
| `bottles_04.jpg` | test | 210 | 9 |
| `bottles_05.jpg` | test | 101 | 8 |
| `bottles_06.jpg` | test | 172 | 15 |
| `bottles_07.jpg` | test | 202 | 12 |
| `bottles_08.jpg` | test | 148 | 8 |

### Traffic camera
Source dataset: [vehicles-q0x2v](https://universe.roboflow.com/roboflow-100/vehicles-q0x2v), CC BY 4.0. Labels used in the app: Car, Bus, Truck.

| File | Source split | Image id in source | Objects |
|---|---|---|---|
| `vehicles_01.jpg` | test | 620 | 8 |
| `vehicles_02.jpg` | test | 650 | 3 |
| `vehicles_03.jpg` | test | 496 | 14 |
| `vehicles_04.jpg` | test | 33 | 10 |
| `vehicles_05.jpg` | test | 395 | 13 |
| `vehicles_06.jpg` | test | 916 | 15 |
| `vehicles_07.jpg` | test | 288 | 6 |
| `vehicles_08.jpg` | test | 342 | 10 |

### Thermal camera
Source dataset: [thermal-dogs-and-people-x6ejw](https://universe.roboflow.com/roboflow-100/thermal-dogs-and-people-x6ejw), CC BY 4.0. Labels used in the app: Person, Dog.

| File | Source split | Image id in source | Objects |
|---|---|---|---|
| `thermal_01.jpg` | test | 1 | 1 |
| `thermal_02.jpg` | test | 20 | 1 |
| `thermal_03.jpg` | test | 23 | 2 |
| `thermal_04.jpg` | test | 40 | 1 |
| `thermal_05.jpg` | test | 10 | 1 |
| `thermal_06.jpg` | test | 19 | 3 |
| `thermal_07.jpg` | test | 25 | 2 |
| `thermal_08.jpg` | test | 27 | 1 |

### Documents
Source dataset: [document-parts](https://universe.roboflow.com/roboflow-100/document-parts), CC BY 4.0. Labels used in the app: Table, Title.

| File | Source split | Image id in source | Objects |
|---|---|---|---|
| `document_01.jpg` | test | 68 | 2 |
| `document_02.jpg` | test | 259 | 2 |
| `document_03.jpg` | test | 116 | 2 |
| `document_04.jpg` | test | 195 | 2 |
| `document_05.jpg` | test | 197 | 2 |
| `document_06.jpg` | test | 317 | 1 |
| `document_07.jpg` | test | 291 | 1 |
| `document_08.jpg` | test | 241 | 3 |
