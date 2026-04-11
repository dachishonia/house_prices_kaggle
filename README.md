# house_prices_kaggle
FreeUni ML Homework 1
# Kaggle House Prices - Advanced Regression Techniques (დავალება 1)



ეს არის რეგრესიის ამოცანა, სადაც მოცემულია უძრავი ქონების მონაცემები და უნდა დავაპრედიქტოთ სახლის ფასი. შეფასება ხდება RMSLE მეტრიკით (Root Mean Squared Logarithmic Error). რადგან მეტრიკა ლოგარითმზეა, საწყის ფასს ჯერ ლოგარითმში გადავიყვან (`log1p`), მოდელს ასე ვასწავლი და ბოლოს პასუხს უკან ვაბრუნებ (`expm1`).

## ჩემი მიდგომა პრობლემის გადასაჭრელად

თავიდან მონაცემებს ვასუფთავებ, ვავსებ გამოტოვებულ მნიშვნელობებს და კატეგორიულ ცვლადები რიცხვებში გადამყავს. მერე ვამატებ ახალ ფიჩერებს, მაგ : საერთო ფართობი, სახლის ასაკი და ა.შ.  
ამის მერე ვტესტავ ფიჩერების შერჩევის ორ გზას: ერთი კორელაციით და მეორე SelectKBest-ით.   
ბოლოს ვტესტავ ბევრ სხვადასხვა მოდელს (Ridge, Lasso, ElasticNet, RandomForest, GradientBoosting, KNN, DecisionTree, ExtraTrees, AdaBoost, SVR). ყველა ექსპერიმენტს ვლოგავ MLflow-ში Dagshub-ზე, რომ ვნახო რომელი მოდელი ჯობია და რომელი overfit-დება ან underfit-დება. საუკეთესო მოდელს ვინახავ Model Registry-ში და ვიყენებ ინფერენსისთვის.

## რეპოზიტორიის სტრუქტურა

```text
├── data/                    # Kaggle-ის მონაცემები (train.csv, test.csv)
├── model_experiment.ipynb   # მონაცემების დამუშავება, ტრენინგი და ექსპერიმენტები
├── model_inference.ipynb    # საუკეთესო მოდელის ჩამოტვირთვა და submission-ის გენერაცია
├── requirements.txt         # Python-ის ბიბლიოთეკები
└── README.md                # პროექტის აღწერა
```

## ყველა ფაილის განმარტება

- **model_experiment.ipynb**: ძირითადი სამუშაო ფაილი. აქ არის Cleaning, Feature Engineering, Feature Selection და Training.
- **model_inference.ipynb**: ეს ფაილი იღებს Registry-დან შენახულ მოდელს და ტესტ სეტზე აკეთებს პროგნოზს `submission.csv`-ის შესაქმნელად.
- **requirements.txt**: Python-ის ბიბლიოთეკების სია.
- **data/**: საქაღალდე სადაც უნდა იყოს კონკურსის ფაილები.

## Feature Engineering

გავაკეთე რამდენიმე ახალი ფიჩერი (ყველაფერი მიწერილია `add_features` ფუნქციაში):

- `TotalSF`: სარდაფის, პირველი და მეორე სართულის ფართობების ჯამი (`TotalBsmtSF` + `1stFlrSF` + `2ndFlrSF`).
- `TotalBathrooms`: აბაზანების ჯამური რაოდენობა (სრული და ნახევარი აბაზანები).
- `HouseAge`: სახლის ასაკი გაყიდვის მომენტში (`YrSold` - `YearBuilt`).
- `RemodAge`: რამდენი წელი გავიდა რემონტიდან გაყიდვამდე.
- `QualMean`: ხარისხის და მდგომარეობის საშუალო ქულა.
- კიდევ დავამატე რამდენიმე ახალი 0/1 ცვლადი: `HasGarage`, `HasPool`, `HasFireplace`, `Has2ndFloor`. ასევე ტერასების საერთო ფართობი (`TotalPorchSF`).

## კატეგორიული ცვლადების რიცხვითში გადაყვანა

გამოვიყენე OneHotEncoder. რადგან ბევრი კატეგორიაა და პირდაპირ რიცხვებად გადაქცევას აზრი არ აქვს. თუ რამე უცნობი კატეგორია შეგვხვდება ტესტ სეტში, ვაიგნორებ (`handle_unknown='ignore'`).

## Nan მნიშვნელობების დამუშავება

- **LotFrontage**: შევავსე უბნების (Neighborhood) მედიანით, რადგან უბანს დიდი მნიშვნელობა აქვს ფართობზე.
- **Alley, PoolQC, Fence და ა.შ.**: Kaggle-ის აღწერის მიხედვით NA ნიშნავს რომ უბრალოდ არ აქვთ ეს რაღაც (მაგალითად აუზი). ამიტომ NA შევცვალე 'None'-ით.
- **დანარჩენი რიცხვითი**: შევავსე მედიანით.
- **დანარჩენი ტექსტური**: შევავსე მოდით.

## Cleaning მიდგომები

ყველა გასუფთავების ლოგიკა გავაერთიანე ერთ ფუნქციაში `clean_data()`, რომ ტესტ სეტზეც და ტრეინზეც ზუსტად ერთნაირად გამეკეთებინა.

## Feature Selection

### გამოყენებული მიდგომები და მათი შეფასება

გავტესტე ორი ვარიანტი:

1. **კორელაცია**: ავიღე მხოლოდ ის რიცხვითი ცვლადები, რომლებსაც ტარგეტთან კორელაცია 0.04-ზე მეტი აქვთ. დანარჩენი წავშალე როგორც ზედმეტი ხმაური.
2. **SelectKBest**: გამოვიყენე f_regression და ავირჩიე საუკეთესო 30 ფიჩერი.

როგორც ვნახე, Ridge-ზე SelectKBest-მა ცოტათი უკეთესი შედეგი მომცა კორელაციის ფილტრთან შედარებით — ამან ridge_kbest ყველა მოდელს შორის საუკეთესო validation RMSE (0.1342) მისცა.

## Training

### ტესტირებული მოდელები

ბევრი მოდელი და ჰაიპერპარამეტრი ვცადე, სულ 50+-მდე ექსპერიმენტი ჩავწერე MLflow-ში. აი ძირითადი მიდგომები:

- **Ridge (baseline, alpha=1)**: მარტივი ბეისლაინი შესადარებლად.
- **Ridge (alpha=100, 1000, 5000)**: ძალიან ბევრი რეგულარიზაცია -- **underfitting**-ის მაგალითი. ტრეინზეც და ვალიდაციაზეც მაღალი RMSE.
- **Lasso, ElasticNet**: L1+L2 რეგულარიზაციის ვარიანტები. მძიმე alpha-ით underfit-დება, მსუბუქი alpha-ით კარგად მუშაობს.
- **DecisionTree (max_depth=None)**: **overfitting**-ის ნათელი მაგალითი -- ტრეინზე RMSE=0, ვალიდაციაზე ცუდი.
- **Random Forest (max_depth=None, min_samples_leaf=1)**: ასევე **overfitting** -- ტრეინზე თითქმის იდეალური, ვალიდაციაზე gap დიდი.
- **Random Forest (max_depth=12, min_samples_leaf=10)**: უფრო დარეგულირებული ვერსია, ბალანსირებული შედეგი.
- **KNN (k=1 vs k=20 vs k=100)**: k=1 overfit, k=100 underfit, k=5-20 ბალანსირებული.
- **GradientBoosting**: გავტესტე სხვადასხვა n_estimators, max_depth, learning_rate კომბინაციები.
- **ExtraTrees, AdaBoost, SVR**: დამატებითი მოდელები რომლებიც გავტესტე შედარებისთვის.

### Overfitting vs Underfitting ანალიზი

- **Underfitting**: Ridge alpha=100+, Lasso alpha=0.1, ElasticNet alpha=1.0, DecisionTree depth=2. ორივე სეტზე მაღალი RMSE, მცირე gap. მოდელი ვერ სწავლობს პატერნებს.
- **Overfitting**: RF max_depth=None, DecisionTree unlimited, KNN k=1, GB n_estimators=800+depth=8. ტრეინზე ძალიან დაბალი RMSE, ვალიდაციაზე ბევრად მაღალი. მოდელი იმახსოვრებს ტრეინინგ მონაცემებს.
- **ბალანსირებული**: Ridge (alpha=1.0, kbest_30) -- ორივე სეტზე კარგი შედეგი (val RMSE=0.1342), მცირე gap (0.0370).

### Hyperparameter ოპტიმიზაციის მიდგომა

ხელით ვცვლიდი პარამეტრებს და ვაკვირდებოდი MLflow-ში. ვუყურებდი gap-ს ტრეინის და ვალიდაციის მეტრიკებს შორის, რომ გამეგო ხომ არ ხდებოდა overfit. Gradient Boosting-ისთვის ვცადე სხვადასხვა learning_rate (0.03-0.2), max_depth (3-8) და n_estimators (100-1000) კომბინაციები.

### საბოლოო მოდელის შერჩევის დასაბუთება

ავირჩიე Ridge (alpha=1.0) SelectKBest (30 ფიჩერი) ფიჩერების შერჩევით, რადგან validation set-ზე ყველაზე დაბალი შეცდომა ჰქონდა (RMSE=0.1342, R²=0.9034). train-სა და validation-ს შორის gap მისაღები იყო (0.0370), ანუ არ ხდებოდა overfit. ეს მოდელი ბოლოს დავატრენინგე მთლიან მონაცემებზე.

## MLflow Tracking

### MLflow ექსპერიმენტების ბმული

ჩემი Dagshub რეპო: [https://dagshub.com/dachishonia/house_prices_kaggle](https://dagshub.com/dachishonia/house_prices_kaggle)

### ჩაწერილი მეტრიკების აღწერა

MLflow-ში ვწერდი ხუთ მეტრიკას:

- `rmse_log_train`: RMSE შეცდომა ტრეინ სეტზე (log სკალაზე).
- `rmse_log_val`: RMSE შეცდომა ვალიდაციის სეტზე (log სკალაზე).
- `mae_log_val`: MAE შეცდომა ვალიდაციის სეტზე.
- `r2_val`: R² სკორი ვალიდაციის სეტზე (რამდენად კარგად ხსნის მოდელი ვარიანსს).
- `gap_train_val`: სხვაობა train და val RMSE-ს შორის (თუ მაღალია, მოდელი overfit-დება).

### საუკეთესო მოდელის შედეგები

საუკეთესო მოდელი იყო `ridge_kbest` (Ridge: alpha=1.0, SelectKBest 30 ფიჩერით). Validation RMSE=0.1342, R²=0.9034. ეს მოდელი დავარეგისტრირე Model Registry-ში `house_prices_best` სახელით.
