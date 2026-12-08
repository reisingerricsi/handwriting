# Kézírás-felismerés neurális hálózatokkal

## 1. A projekt célja

A projekt célja, hogy kézzel írt szövegsorokról készült képekből géppel
feldolgozható szöveget állítson elő. A feladat a kézírás-felismerés, angol
nevén *handwritten text recognition* (HTR). A projekt két megközelítést
használ: egy saját tanítású, konvolúciós és visszacsatolt rétegekből álló
CRNN-t, valamint egy transzformeralapú TrOCR-modellt. A két modell
felismerési hibája és futási ideje azonos tesztképeken összehasonlítható.

A megoldás elsősorban **egyetlen szövegsort tartalmazó képekre** készült.
A TrOCR-hoz tartozik egy egyszerű, több sorból álló oldalak feldarabolását
segítő funkció is, de ez nem általános dokumentumfeldolgozó rendszer.

## 2. Felhasznált eszközök

| Eszköz | Szerepe |
|---|---|
| Python | A programok futtatása |
| PyTorch | A neurális hálózatok tanítása és futtatása |
| Hugging Face Transformers | A TrOCR-modell és a hozzá tartozó feldolgozó |
| Pillow és NumPy | Képek betöltése és előfeldolgozása |
| IAM Handwriting Database | Angol nyelvű kézírásminták és átírásaik |

A tanítás CPU-n is elindítható, de egy CUDA-kompatibilis NVIDIA GPU jelentősen
csökkentheti a futási időt. A GPU használatához megfelelő NVIDIA-illesztőprogram
és CUDA-t támogató PyTorch-telepítés szükséges.

## 3. Az adatok előkészítése

Az [IAM Handwriting Database](https://fki.tic.unibe.ch/databases/iam-handwriting-database)
kézzel írt angol szövegeket tartalmaz. Letöltése regisztrációhoz kötött;
felhasználásakor az adatbázis feltételeit kell követni. A projekthez a
`lines.tgz` képei és az `ascii.tgz` archívumban található `lines.txt`
átírásai szükségesek.

A várt könyvtárszerkezet:

```text
iam/
├── ascii/
│   └── lines.txt
└── lines/
    └── a01/
        └── a01-000u/
            └── a01-000u-00.png
```

Az `iam_dataset.py` beolvassa a sorok azonosítóit és átírásait. Csak az `ok`
állapotú, nem üres átírással rendelkező és ténylegesen létező képeket veszi
figyelembe. Az átírásokban szereplő `|` szóelválasztókat szóközzé alakítja.

Az adatokat **űrlaponként**, rögzített véletlen kezdőértékkel (42) osztja
tanító-, validációs és teszthalmazra. Az arány az űrlapok számára nézve
megközelítőleg 80%, 10%, 10%; a sorok aránya eltérhet. Egy űrlap sorai nem
kerülnek különböző halmazokba, de ez a felosztás nem garantálja, hogy ugyanaz
a személy csak egy halmazban szerepel.

## 4. A modellek működése

### 4.1. CRNN: CNN + BiLSTM + CTC

A CRNN a kép feldolgozásához és a karaktersorozat előállításához többféle
neurális réteget kapcsol össze:

1. A képet szürkeárnyalatossá alakítja, 64 pixel magasra méretezi, a
   szélességét legfeljebb 1024 pixelben korlátozza, majd invertálja és
   normalizálja.
2. A konvolúciós hálózat (CNN) vizuális jellemzőket nyer ki a képből.
3. A kétirányú LSTM-rétegek (BiLSTM) mindkét irányból figyelembe veszik a
   sor környezetét.
4. A CTC (*Connectionist Temporal Classification*) veszteségfüggvény lehetővé
   teszi a tanítást anélkül, hogy minden karakter képen belüli helyét külön
   meg kellene adni. A felismerés során a program a legvalószínűbb
   karaktereket választja, majd összevonja az ismétléseket és elhagyja a
   CTC üres jelét.

A tanítás során kis mértékű véletlen kontrasztváltoztatás és zaj segíti az
adatok változatosságát. A hálózat súlyai véletlen kezdőértékekkel indulnak,
az optimalizáló AdamW, változó tanulási rátával.

Fontos korlát, hogy a CRNN rögzített karakterkészlete angol betűket,
számjegyeket és egyes írásjeleket tartalmaz. A készletből hiányzó karaktereket
a tanítási kód kihagyja, így például a magyar ékezetes betűk felismerésére ez
a modell jelenlegi formájában nem alkalmas.

### 4.2. TrOCR: transzformeralapú felismerés

A TrOCR egy kép-kódolóból és egy szövegdekóderből álló modell. A képet az
előfeldolgozó a modell számára megfelelő formátumra alakítja, a dekóder pedig
tokenenként állítja elő a szöveget. A szöveges címkéket a tokenizer bontja
tokenekre; a kód legfeljebb 128 token hosszúságú címkékkel dolgozik, a
hosszabbakat levágja.

A `finetune_trocr.py` alapértelmezés szerint **véletlen súlyokkal** hozza
létre a modellt. A modell konfigurációját, tokenizerét és képfeldolgozóját
azonban a `microsoft/trocr-base-handwritten` modellből tölti le. Az opcionális
`--pretrained` kapcsoló esetén a már betanított súlyokat is betölti, vagyis
ilyenkor finomhangolás történik, nem nulláról induló tanítás. A TrOCR tanítása
számításigényes; a nulláról történő tanítás sokáig tarthat.

## 5. Tanítás és használat

Az alábbi példák Windows parancssorban használhatók, a projekt könyvtárából.
Feltételezik, hogy az IAM gyökérkönyvtárában található az `ascii` és a
`lines` mappa. A telepítéshez:

```cmd
python -m pip install -r requirements.txt
```

A GPU rendelkezésre állása ellenőrizhető:

```cmd
python -c "import torch; print(torch.cuda.is_available())"
```

Ha az eredmény `True`, a tanítók automatikusan a GPU-t választják; egyébként
CPU-t használnak. CUDA-t támogató PyTorch telepítéséhez a
[PyTorch telepítési útmutatója](https://pytorch.org/get-started/locally/)
adja meg az aktuális parancsot.

### CRNN tanítása és kipróbálása

```cmd
python train_crnn.py --iam-root "C:\utvonal\iam" --epochs 50
python predict_crnn.py "sor.png" --checkpoint crnn.pt
```

Az alapértelmezett kötegméret 16; GPU-memóriahiány esetén például a
`--batch-size 4` kapcsolóval csökkenthető. A program minden korszak
(*epoch*, a tanítóhalmaz egy feldolgozása) végén kiírja a tanítási veszteséget
és a validációs hibákat. A legjobb validációs karakterhiba alapján kiválasztott
súlyokat alapértelmezés szerint `crnn.pt` néven menti.

### TrOCR tanítása és kipróbálása

```cmd
python finetune_trocr.py --iam-root "C:\utvonal\iam" --epochs 50 --batch-size 1
python recognize.py "sor.png" --model trocr-iam
```

Az 1-es kötegméret memóriatakarékos kiindulópont; a szükséges memória a
hardvertől és a beállításoktól függ. A program 100 lépésenként veszteséget,
minden korszak végén validációs hibákat ír ki. A legjobb modell és a
feldolgozó alapértelmezés szerint a `trocr-iam` könyvtárba kerül. Az első
futtatáshoz internetkapcsolat szükséges a konfiguráció és a feldolgozó
letöltéséhez.

Előre tanított súlyok finomhangolása például a következő paranccsal indítható:

```cmd
python finetune_trocr.py --iam-root "C:\utvonal\iam" --pretrained --epochs 3 --lr 5e-6
```

Mindkét tanító a legjobb modellt menti, de **nem ment külön tanítási
statisztikatörténetet**, és nem támogatja a megszakított tanítás folytatását.
A modell csak a validáció után kerül mentésre; az első korszak közbeni
megszakítás esetén nem készül új ellenőrzőpont.

## 6. Kiértékelés és összehasonlítás

A programok két hibamértéket használnak:

- **CER (Character Error Rate):** a karakterek szintjén szükséges beszúrások,
  törlések és cserék száma osztva a referencia karaktereinek számával.
- **WER (Word Error Rate):** ugyanez szavak szintjén, a referencia szavainak
  számával osztva.

Mindkét mutatónál a kisebb érték jobb, a 0 tökéletes egyezést jelent. A
beszúrások miatt az érték akár 100% fölé is kerülhet. A tanítás végén a
program a legjobb validációs modell teszthalmazon kapott CER- és WER-értékét
írja ki.

A tanított CRNN és az alapértelmezett előre tanított TrOCR összehasonlítása:

```cmd
python compare_models.py --iam-root "C:\utvonal\iam" --checkpoint crnn.pt --limit 100
```

A `--limit 100` az első 100 tesztsorra korlátozza a futtatást; elhagyásával a
teljes teszthalmaz feldolgozható. A program mindkét modellre összesített
CER-t, WER-t és átlagos soronkénti időt ír ki, valamint a referencia- és
felismert szövegeket a `comparison.csv` fájlba menti. Az időmérés tartalmazza
a képfeldolgozást és a dekódolást, de a modellek betöltését nem.

Az összehasonlítás értelmezésekor fontos, hogy a
`microsoft/trocr-base-handwritten` modellt már finomhangolták az IAM-adatokon.
Tanítóadatai átfedhetnek a projekt véletlenszerűen kialakított tesztadataival,
ezért az eredmény nem feltétlenül független mérés. A CRNN teszthalmaza csak
akkor tekinthető elkülönítettnek, ha a súlyokat ugyanezen adatkészlettel és
az alapértelmezett felosztással tanították. Független képek használata
megbízhatóbb összehasonlítást tesz lehetővé.

Saját, egysoros képeken mindkét modell külön is kipróbálható:

```cmd
python predict_crnn.py "sajat-sor.png" --checkpoint crnn.pt
python recognize.py "sajat-sor.png"
```

Utóbbi parancs az előre tanított TrOCR-t használja; saját TrOCR-súlyokhoz
megadható a `--model trocr-iam`. A jelenlegi összehasonlító program csak
IAM-formátumú adatokat kezel, ezért saját képekre nem számol automatikusan
CER- és WER-értéket.

## 7. Eredmények és korlátok

A tényleges eredmények a tanított súlyoktól, a futtatási beállításoktól és a
tesztadatoktól függenek. A program nem tartalmaz előre rögzített mérési
eredményeket; a bemutatáshoz a futtatás során kapott CER-, WER- és időadatokat
kell feljegyezni. A képminőség, a kézírás változatossága, a nyelv, valamint a
tanításhoz rendelkezésre álló számítási kapacitás mind befolyásolják a
felismerést.

Az IAM angol nyelvű adatai és a CRNN karakterkészlete miatt a projekt jelenlegi
állapotában nem jelent megbízható magyar kézírás-felismerő megoldást. A
többsoros oldalak egyszerű vízszintes térközök alapján történő felbontása
ferde soroknál vagy összetett elrendezésnél szintén hibázhat.

## 8. Források

- [IAM Handwriting Database](https://fki.tic.unibe.ch/databases/iam-handwriting-database)
- [TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models](https://arxiv.org/abs/2109.10282)
- [Microsoft TrOCR modellkártya](https://huggingface.co/microsoft/trocr-base-handwritten)
- [PyTorch dokumentáció](https://docs.pytorch.org/)
