# Brain Tumor MRI Classifier

Ծրագիրը ներառում է Brain MRI պատկերների դասակարգիչ, վեբ ինտերֆեյս, օգտատիրոջ հաշիվ և կանխատեսումների պատմություն։ Վերբեռնված պատկերը նախ ստուգվում է censor մոդելով, ապա հիմնական MRI մոդելը այն դասակարգում է չորս դասերից մեկում՝ `glioma`, `meningioma`, `notumor`, `pituitary`։ `Brain_Tumor_MRI_3.pth`-ը հիմնական մոդելի fine-tuned և բարելավված տարբերակն է։

## 1. Ընդհանուր օգտագործում

Այս բաժինը նկարագրում է գործող հավելվածի գործարկումը և հիմնական ֆայլերը `Models`-ից մինչև `SQL Code`։ Մոդելների ուսուցման ու փորձերի ֆայլերը կներկայացվեն ստորև՝ առանձին բաժիններում։

### Պանակների և ֆայլերի դերը

- `Models/Brain_Tumor_MRI_3.pth` — հիմնական ResNet34 դասակարգչի կշիռները։ Մոդելը կանխատեսում է վերևում նշված չորս MRI դասերից մեկը։
- `Models/Brain_Tumor_MRI_Censor.pth` — ResNet34 censor մոդելի կշիռները։ Այն որոշում է՝ պատկերը Brain MRI դասին է պատկանում, թե ոչ։ Այն հատուկ MRI վավերացնող կամ բժշկական ստուգող համակարգ չէ․ ընտրում է իր ուսուցման դասերից ամենահավանականը։
- `Models/Brain_Tumor_SimpleCNN.pth` — SimpleCNN փորձնական մոդելի կշիռները։ Գործող `BrainTumor.py` վեբ հավելվածը սա չի բեռնում։
- `BrainTumor.py` — հավելվածի մուտքի կետը։ Բեռնում է censor և հիմնական մոդելները, պատրաստում է պատկերը, ցույց է տալիս կանխատեսման հավանականությունները և գործարկում Gradio/FastAPI կայքի backend-ը։
- `db.py` — PostgreSQL կապը, հաշվի գրանցումն ու մուտքը, session-ները, պատմության տվյալներն ու վերբեռնված նկարների պահպանումը կառավարող գործառույթները։ Գաղտնաբառերը պահվում են salted scrypt hash-ով։
- `DS_ML.py` — տվյալների գիտության և մեքենայական ուսուցման փորձերի համար նախատեսված ֆայլ։ Գործող հավելվածի հիմնական մեկնարկային ֆայլը չէ։
- `requirements-db.txt` — PostgreSQL-ի `psycopg` վարորդի կախվածությունն է։ Միայն այս ֆայլը չի տեղադրում հավելվածի բոլոր փաթեթները՝ PyTorch, torchvision, Gradio, FastAPI, Pillow և մյուսները նույնպես պետք են։
- `.env.example` — PostgreSQL կարգավորումների ձևանմուշ է՝ օրինակային արժեքներով։ Դրանից ստեղծիր քո տեղային `.env` ֆայլը և լրացրու տվյալների բազայի մուտքի տվյալները։ `.env`-ը գաղտնի տվյալներ է պարունակում և GitHub մի՛ ուղարկիր։
- `.gitignore` — անտեսում է `uploads`-ի բովանդակությունը և Python-ի cache ֆայլերը։ `uploads`-ը պահվում է, որպեսզի դատարկ պանակը մնա նախագծում։
- `uploads` — մուտք գործած օգտատերերի վերբեռնած պատկերները պահվում են ըստ օգտատիրոջ ID-ի։ Գրանցված պատմության համար պահուստավորել է պետք և՛ այս պանակը, և՛ տվյալների բազան։
- `WebSite/index.html` — գլխավոր/overview էջն է և նախագծի մասին տեղեկատվությունը։
- `WebSite/model.html` — պարունակում է `/model/` հասցեի Gradio ինտերֆեյսը ցուցադրող iframe-ը։
- `WebSite/account.html` — գրանցման, մուտքի, ելքի, պրոֆիլի և կանխատեսումների պատմության էջն է։
- `WebSite/style.css` — կայքի ընդհանուր ձևավորումն ու հարմարեցվող դասավորությունն է։
- `WebSite/Images/RomanOS_Logo.png` — favicon/լոգոյի պատկերն է։
- `WebSite/Images/The_Project_Tree.png` — նախագծի կառուցվածքի նկարն է։
- `WebSite/Images/sql_table.png` — տվյալների բազայի աղյուսակների պատկերը։
- `SQL Code` — PostgreSQL աղյուսակներն ու ինդեքսը ստեղծող SQL հրահանգներն են։ Ֆայլը վերջավորություն չունի։

### Պահանջներ

- Python 3.10 կամ ավելի նոր տարբերակ։
- PostgreSQL տեղադրված և աշխատող տվյալների բազայի սերվեր։
- Երկու գործող մոդելային ֆայլերը՝ `Models/Brain_Tumor_MRI_3.pth` և `Models`։
- Python փաթեթներ՝ PyTorch, torchvision, Gradio, FastAPI, Uvicorn, Pillow, NumPy, Pydantic և `psycopg[binary]`։ CUDA օգտագործելու դեպքում տեղադրել համակարգչին համապատասխան PyTorch տարբերակը։

### Տեղադրում և գործարկում

Հրամանները գործարկիր repository-ի արմատային պանակից՝ այն պանակից, որտեղ գտնվում են `BrainTumor.py`, `Models` և `SQL Code`-ը։ PowerShell-ի օրինակ՝

1. Ստեղծիր և ակտիվացրու վիրտուալ միջավայր։

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Տեղադրիր տվյալների բազայի վարորդը։ Այնուհետև տեղադրիր հավելվածի մնացած փաթեթները։ PyTorch-ի CUDA տարբերակի համար հետևիր PyTorch-ի պաշտոնական տեղադրման ընտրիչին։

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements-db.txt
   python -m pip install torch torchvision gradio pillow numpy fastapi uvicorn pydantic
   ```

3. PostgreSQL-ում ստեղծիր դատարկ տվյալների բազա, օրինակ՝ `brain_tumor_db`։ Բացիր `SQL Code` ֆայլը pgAdmin-ի Query Tool-ում՝ ընտրելով այդ բազան, և գործարկիր ամբողջ SQL-ը մեկ անգամ։ Այն ստեղծում է `users_info` և `history` աղյուսակներն ու `history.user_name_id` դաշտի ինդեքսը։ Աղյուսակները ստեղծելուց հետո SQL-ը կրկին մի գործարկիր, քանի որ հրահանգները նախատեսված չեն արդեն գոյություն ունեցող աղյուսակների վրա նորից աշխատելու համար։

4. `.env.example`-ի պատճենը պահիր նույն պանակում `.env` անունով և պատճենի մեջ լրացրու քո PostgreSQL տվյալները։ Եթե `.env`-ն արդեն կա, մի՛ վերագրիր այն․ բացիր ու թարմացրու անհրաժեշտ արժեքները։

   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   notepad .env
   ```

   Օրինակային դաշտերն են `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER` և `PGPASSWORD`։ `PGHOST`-ը թող `127.0.0.1`, եթե PostgreSQL-ը նույն համակարգչում է։ `.env.example`-ում իրական գաղտնաբառ մի՛ գրիր։

5. Համոզվիր, որ պահանջվող երկու `.pth` ֆայլերն իրենց նշված անուններով գտնվում են `Models` պանակում։ `BrainTumor.py`-ը բեռնում է հենց `Brain_Tumor_MRI_3.pth` և `Brain_Tumor_MRI_Censor.pth` ֆայլերը։

6. Գործարկիր հավելվածը․

   ```powershell
   python BrainTumor.py
   ```

   Ծրագիրը տեղային սերվերը սկսում է `http://127.0.0.1:8000` հասցեում և փորձում է այդ հասցեն բացել բրաուզերում։ Կայքում կարող ես բացել **Model** բաժինը և ուղարկել նկար։ Գրանցված չլինելով էլ կարելի է կանխատեսում ստանալ։ Գրանցված ու մուտք գործած օգտատիրոջ կանխատեսումները, մերժված նկարները և պատկերները պահվում են պատմության մեջ։

### Կայքի աշխատանքի հոսքը

1. Օգտատերը պատկերը վերբեռնում է Gradio ինտերֆեյսով։
2. `BrainTumor.py`-ը այն դարձնում է RGB, չափափոխում է `224 × 224` և կիրառում ImageNet-ի mean/std նորմալացումը։
3. Censor մոդելի ամենաբարձր ելքով դասը համեմատվում է Brain MRI դասի ինդեքսի հետ։ Եթե այն չի համընկնում, հավելվածը ցույց է տալիս `This is not Brain MRI`։
4. Ընդունված պատկերը մշակվում է հիմնական մոդելով։ Արդյունքում ցուցադրվում են չորս դասերի հավանականությունները։
5. Եթե օգտատերը մուտք է գործել, պատկերը պահվում է `uploads` պանակում, իսկ արդյունքը՝ PostgreSQL-ի `history` աղյուսակում։ Եթե օգտատերը մուտք գործած չէ, արդյունքը չի պահպանվում պատմության համար։

### Տվյալների բազայի աղյուսակները

`SQL Code`-ը ստեղծում է երկու աղյուսակ․

- `users_info` — օգտատիրոջ ներքին ID, եզակի 8-նիշ `name_id`, եզակի Gmail հասցե, անուն և գաղտնաբառի hash։ `name_id`-ը օգտագործվում է պատմության աղյուսակի հետ կապի համար։ Անունը սահմանափակված է 50 նիշով, իսկ Gmail-ը պետք է լինի `@gmail.com` հասցե։
- `history` — պատմության գրառման ID, օգտատիրոջ `name_id`, պատկերի հարաբերական ուղի, ամսաթիվ, ժամ և `ai_prediction` JSONB դաշտը։ `ai_prediction`-ում պահվում են ընդունված պատկերի դասային հավանականությունները կամ մերժման վիճակն ու պատճառը։ Օգտատիրոջ ջնջման դեպքում նրան պատկանող պատմության տողերն էլ ջնջվում են (`ON DELETE CASCADE`)։

Կայքի կանխատեսումները ուսումնական/փորձնական նպատակների համար են և բժշկական ախտորոշում չեն։

## 2. Information about model

`Information about model/` պանակը պարունակում է մոդելների validation/test արդյունքները, համեմատական չափումները և սխալ կանխատեսումների օրինակները։ Այստեղի սկրիպտերը հիմնական կայքը գործարկելու համար պարտադիր չեն։

Տվյալների բոլոր աղբյուրների հղումները գտնվում են `WebSite/index.html` ֆայլում՝ **About Data** բաժնում։

Եթե այս բաժնի որևէ գործիքի համար անհրաժեշտ ZIP ֆայլը չունես, բացիր `WebSite/index.html`-ը և **About Data** բաժնի համապատասխան հղումից ներբեռնիր dataset-ը։ Ներբեռնած արխիվի անունը համեմատիր օգտագործվող սկրիպտի մեջ նշված ZIP անունի հետ, ապա դիր այն տվյալ սկրիպտի սպասած պանակում։

**Նախքան որևէ Python սկրիպտ գործարկելը, մանրամասն ուսումնասիրիր դրա կոդը և ստուգիր մուտքային ու ելքային ուղիները։** Հատկապես `data_preparing.py`-ն գործարկելուց առաջ ստուգիր՝ ինչ պանակներ ու ֆայլեր է ստեղծում կամ փոխում։ Սկրիպտերի տարբերակները կարող են փոխվել, ուստի README-ի նկարագրությունը կարող է չհամընկնել հետագայում փոփոխված կոդի հետ։

### `validation confusion matrix/`

Այս պանակի `Brain_Tumor_MRI_3_confusion.png` և `Brain_Tumor_MRI_3_confusion.csv` ֆայլերը վերջնական fine-tuned `Brain_Tumor_MRI_3` մոդելի validation արդյունքներն են։ PNG-ը confusion matrix-ի տեսողական տարբերակն է, իսկ CSV-ը պահում է թվային արժեքները։ Դրանք training-ի ընթացքում պահված validation set-ի արդյունքներն են, ոչ թե անկախ Test հավաքածուի չափումները։

### `tumor model test/`

Այս պանակը նախատեսված է նույն պիտակավորված Test հավաքածուի վրա `Brain_Tumor_MRI_3.pth` և `Brain_Tumor_SimpleCNN.pth` մոդելները գնահատելու և համեմատելու համար։

- `Test/` — թեստային պատկերների տեղն է։ Դրա ներսում պետք է լինեն չորս դասերի պանակները՝ `glioma`, `meningioma`, `notumor`, `pituitary`։ Սկրիպտը նաև ճանաչում է մի քանի այլընտրանքային պանակների անուններ, բայց այս canonical անուններն են առաջարկվողը։
- `test_preparing.py` — ZIP-ից պատկերներ է ավելացնում `Test/` պանակին։ Այն չի պատրաստում սկզբնական `train/` և `validation/` պանակները։ Նախ դրանք պետք է ստանալ՝ առաջին MRI dataset-ի երկու ZIP-երը ֆիլտրելով ու միավորելով։ Այնուհետև ներբեռնիր source3 dataset-ի ZIP-ը և փոխանցիր դրա անունը կամ ուղին սկրիպտին։ Source3-ից ընտրված տվյալները կազմում են թեստային հավաքածուի մոտ 99.9%-ը։ Սկրիպտը SHA-256-ով բացառում է նույնական ֆայլերը, որոնք արդեն կան `train/`, `validation/`, `Test/`-ում կամ կրկնվում են ZIP-ի ներսում։ Այն ավելացնում է նոր պատկերները համապատասխան դասի պանակներում։

  Հրամանը գործարկիր repository-ի արմատից․

  ```powershell
  python ".\Information about model\tumor model test\test_preparing.py" "source3_dataset.zip"
  ```

  Փոխարինիր `source3_dataset.zip`-ը քո ներբեռնած ZIP-ի իրական անունով կամ ուղով։ Սկրիպտը նաև ընդունում է բացարձակ ուղի։ Այն պահանջում է, որ `train/`, `validation/` և `Information about model/tumor model test/Test/` արդեն գոյություն ունենան։
- `metrics.py` — անցնում է `Test/`-ի չորս դասերի պատկերներով և գնահատում նշված երկու մոդելները։ Արդյունքում տպում է accuracy, precision, recall, F1, cross-entropy loss և confusion matrix-ները, համեմատում է մոդելների չափումները և ստեղծում է `model_comparison_report.json`, `model_comparison.csv` ու `metrics_confusion_matrix.png`։ Արդյունքների ֆայլերը գրվում են հենց `tumor model test/` պանակում։

  Գործարկելու համար՝

  ```powershell
  python ".\Information about model\tumor model test\metrics.py"
  ```

  Test հավաքածուն փոխելու կամ այլ տեղից կարդալու համար կարելի է փոխանցել `--test-dir`։ Batch-ի չափը փոխվում է `--batch-size`-ով։

### `Models fails/`

Այս պանակում պահվում են մոդելների ձախողված կամ անսովոր կանխատեսումների օրինակներն ու դրանց ուսումնասիրությունը։

#### `Models fails/MRI model fails/`

- `data_preparing.py` — առաջին MRI dataset-ի ZIP արխիվից `Training/` պատկերները հանում է այս պանակի մեջ՝ դասային ենթապանակներով։ Այս պատրաստված պատկերներն օգտագործվել են սկզբնական մոդելի training-ի համար։ Աշխատելու համար dataset-ի ZIP ֆայլը պետք է լինի հենց `MRI model fails/` պանակում և կոչվի `brain-tumor-mri-dataset.zip`, ինչպես նշված է սկրիպտում։ Գործարկելու օրինակ՝

  ```powershell
  python ".\Information about model\Models fails\MRI model fails\data_preparing.py"
  ```

- `wrong_predictions_founder.py` — բեռնում է `Models/Brain_Tumor_MRI_3.pth`-ը, անցնում այդ պանակի դասային պատկերներով և սխալ կանխատեսվածները պահում `Prediction fails/` պանակում։ Ֆայլի անունը ցույց է տալիս հերթական համարը, մոդելի կանխատեսած դասը և իրական դասը, օրինակ՝ `3_glioma_notumor.jpg`։
- `explanation_attempt.py` — կարդում է `Prediction fails/`-ի պատկերները և `Brain_Tumor_MRI_3.pth`-ի `layer4[-1]` շերտի Grad-CAM ակտիվություններից ստեղծում heatmap overlay-ներ՝ `Image heatmaps/` պանակում։ Դրանք ցույց են տալիս մոդելի կանխատեսված դասի հետ կապված ակտիվ հատվածները և կարող են օգնել սխալները ուսումնասիրելիս․ ինքնուրույն չեն ապացուցում, թե մոդելի սխալի պատճառը որն է։
- `Explanation` — հեղինակի ուսումնասիրությունն է՝ յուրաքանչյուր սխալ օրինակի հնարավոր պատճառների, architecture-ի և heatmap-ների դիտարկումների մասին։ Այն ներառում է վարկածներ, ոչ բոլոր դեպքերում հաստատված պատճառահետևանքային եզրակացություններ։
- `Prediction fails/` — պահպանված սխալ դասակարգված սկզբնական պատկերները։
- `Image heatmaps/` — դրանց համապատասխան Grad-CAM overlay պատկերները։

#### `Models fails/Censor model fails/`

Այս պանակում կան censor մոդելի խնդրահարույց կամ անսովոր օրինակներ՝ երեխայի MRI, գունավոր ուղեղի պատկեր, մի քանի ուղեղ պարունակող պատկեր և երկու ընկույզի պատկեր։ `Explanation` ֆայլը հեղինակի գրառումն է, թե ինչու կարող էին այդ օրինակները անցնել կամ շփոթեցնել censor մոդելին։ Դրանք վերլուծական օրինակներ են, ոչ թե ավտոմատ թեստի արդյունքների աղյուսակ։

## 3. Create models on your own

`Create models on your own/` պանակի սկրիպտերը առանձին ուսուցման փորձերի համար են։ Դրանք գործող կայքի checkpoint-երը ինքնաբերաբար չեն փոխարինում։ Նախքան որևէ սկրիպտ գործարկելը մանրամասն կարդա դրա կոդը, CONFIG արժեքները, ZIP-ի ուղիները, ելքային պանակները և checkpoint-ի անունը․ ZIP-ի սխալ անունը կամ արդեն գոյություն ունեցող ելքային պանակը կարող է կանգնեցնել պատրաստման ընթացքը։ Dataset-ի հղումները գտնվում են `WebSite/index.html`-ի **About Data** բաժնում։

Սկրիպտերի ներկայիս կոդի կարևոր տարբերություն․ `BrainTumor_train.py`-ը ResNet34-ը զրոյական կշիռներից չի սովորեցնում։ Կարգավորումներում միացված է ImageNet նախնական ուսուցման կշիռների օգտագործումը, backbone-ը սառեցվում է, և LoRA adapter-ներն ու չորս դասի նոր classifier-ն են fine-tune արվում։ Սա առանձին ուսուցման սկրիպտ է, ոչ թե գործող `Brain_Tumor_MRI_3.pth`-ի շարունակություն։ `SimpleCNN_train.py`-ը իր պարզ CNN-ը սովորեցնում է զրոյից։ Նախագծի հիմնական `Brain_Tumor_MRI_3.pth`-ի պատմությունն առանձին է․ սկզբնական ուսուցումից հետո այն fine-tune արվել և բարելավվել է։

### ZIP ֆայլերի ընդհանուր կանոն

Ներբեռնված ZIP ֆայլերը դիր հիմնական `Brain tumor` պանակում՝ նույն տեղում, որտեղ `BrainTumor.py`-ն է։ Մինչև տվյալների պատրաստման սկրիպտ գործարկելը ստուգիր՝ կոդում ZIP-ի անունը ֆիքսվա՞ծ է, թե՞ պետք է որպես հրամանի արգումենտ փոխանցել։ Եթե անունը ֆիքսված է, համեմատիր այն քո ներբեռնած ֆայլի իրական անվան հետ և անհրաժեշտության դեպքում վերանվանիր ZIP-ը կամ կոդում փոխիր ուղին։ Եթե անունը բաց է թողնված, հրամանում փոխանցիր իրական անունը/ուղին։ Այս պանակի պատրաստման սկրիպտերը սովորաբար չեն վերագրում արդեն գոյություն ունեցող պատրաստված output պանակները․ կրկնակի պատրաստումից առաջ ստուգիր դրանց հաղորդագրությունները և կոդը։

### `1 - Brain tumor and SimplecNN model/`

Այս պանակի երեք սկրիպտերը նույն պատրաստված չորս դասի MRI dataset-ն են օգտագործում։ Գործարկման հերթականությունը՝ նախ պատրաստել տվյալները, հետո առանձին աշխատեցնել ցանկալի training սկրիպտը։

1. `data_preparing.py` — հրամանի տողից ստանում է երկու ZIP ֆայլի անուն/ուղի, կարդում դրանց train և test/validation դասավորված պատկերները, SHA-256-ով հեռացնում է կրկնօրինակները և պատրաստում է հիմնական պանակում `train/` ու `validation/` պանակները՝ չորս դասերի ենթապանակներով։ ZIP-երի անունները կոդում ֆիքսված չեն։ Դրանք պետք է լինեն հիմնական `Brain tumor` պանակում կամ հրամանում տաս դրանց բացարձակ ուղիները։ Օգտագործիր, օրինակ՝

   ```powershell
   python ".\Create models on your own\1 - Brain tumor and SimplecNN model\data_preparing.py" "dataset_part1.zip" "dataset_part2.zip"
   ```

   Փոխարինիր երկու օրինակային անունները իրական ZIP անուններով։ Սկրիպտը մի գործարկիր, եթե `train/` կամ `validation/` արդեն կան․ նախ ստուգիր՝ դրանք պետք են պահել, թե նորից պատրաստել։

2. `BrainTumor_train.py` — կարդում է վերևի `train/` և `validation/` պանակները, fine-tune է անում ResNet34-ի LoRA adapters-ն ու նոր classifier-ը և validation loss-ով ընտրում լավագույն checkpoint-ը։ Ընթացիկ կոդով պահում է `Create models on your own/1 - Brain tumor and SimplecNN model/Models/Brain_Tumor_ResNet34_LoRA.pth` ֆայլը։ Այն ինքնաբերաբար չի տեղադրում checkpoint-ը հիմնական `Models` պանակում և չի փոխարինում կայքի `Brain_Tumor_MRI_3.pth`-ը։

   ```powershell
   python ".\Create models on your own\1 - Brain tumor and SimplecNN model\BrainTumor_train.py"
   ```

3. `SimpleCNN_train.py` — նույն `train/` ու `validation/` պանակներից սովորեցնում է առանձին փոքր CNN՝ առանց ResNet34-ի։ Լավագույն validation macro-F1 checkpoint-ը պահում է `Create models on your own/1 - Brain tumor and SimplecNN model/Models/Brain_Tumor_SimpleCNN_custom.pth` ուղում։ Սա ևս չի փոխարինում հիմնական `Models/Brain_Tumor_SimpleCNN.pth` ֆայլին։

   ```powershell
   python ".\Create models on your own\1 - Brain tumor and SimplecNN model\SimpleCNN_train.py"
   ```

### `2 - Censore model/`

Այս պանակում censor մոդելի training-ի համար միացվում են երեք տարբեր աղբյուրների պատրաստված տվյալները։ Բոլոր ZIP-երը դիր հիմնական `Brain tumor` պանակում։ Սկզբում գործարկիր երեք պատրաստման սկրիպտերը՝ ներքևում նշված հերթականությամբ, հետո՝ `Censore_train.py`։

- `data_preparing_tumors.py` — կարդում է `brain-tumor.zip`-ի `2 classes/yes` և `2 classes/no` պանակները, հեռացնում է նույնական կրկնօրինակները և պատրաստում `train_tumor/` ու `validation_tumor/` պանակները։
- `data_preparing_bones.py` — կարդում է `human-bone-fractures-image-dataset-hbfmid.zip`-ի `train/images`, `valid/images` և `test/images` պատկերները, գտնում է exact և perceptual near-duplicates ու պատրաստում `train_bones/` և `validation_bones/` պանակները։
- `data_preparing_imagenet.py` — կարդում է `stable-imagenet1k.zip`-ից ընտրված ImageNet դասերը և պատրաստում `train_imagenet/` ու `validation_imagenet/` պանակները։ Այս ZIP-ը ներբեռնելիս նախատեսիր մոտ 10 GB պահեստային տարածք։ Սկրիպտն ինքը ընտրանքային ենթաբազմություն է պատրաստում, բայց սկզբնական ZIP-ը մեծ է։

Գործարկիր հրամանները repository-ի արմատից․

```powershell
python ".\Create models on your own\2 - Censore model\data_preparing_tumors.py"
python ".\Create models on your own\2 - Censore model\data_preparing_bones.py"
python ".\Create models on your own\2 - Censore model\data_preparing_imagenet.py"
```

Այս երեք սկրիպտերը ստեղծում են վեց պանակ՝ `train_tumor/`, `validation_tumor/`, `train_bones/`, `validation_bones/`, `train_imagenet/`, `validation_imagenet/`։ Ֆիքսված ZIP անունները փոխելուց առաջ ստուգիր համապատասխան սկրիպտի `ZIP_PATH`-ը։ Եթե output պանակներն արդեն կան, կոդը կարող է կանգ առնել՝ կրկնակի overwrite-ից խուսափելու համար։

`Censore_train.py`-ը միավորում է պատրաստված երեք աղբյուրները և սովորեցնում է ResNet34 censor մոդելը․ tumor yes/no պատկերները դասվում են `brain_mri` ելքին, bone նկարները՝ `bone_xray` ելքին, իսկ ImageNet-ը տրամադրում է 1000 դասերը։ Ընթացիկ կոդով լավագույն checkpoint-ը պահվում է `Create models on your own/2 - Censore model/Models/Your_MRI_Censore_Model.pth` ֆայլում, ոչ թե հիմնական `Models/Brain_Tumor_MRI_Censor.pth` ուղում։

```powershell
python ".\Create models on your own\2 - Censore model\Censore_train.py"
```



