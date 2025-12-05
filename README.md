

git commit -am "päivitetty final project"
git subtree split --prefix="2025/AI-theme III Image Classification in Medical Field/Final_project" -b shared_final
git push finalshare shared_final:main --force


# ohjeita käyttöön ja säätöön

# miten ajetaan komentoriviltä
# python3 main.py --backbone resnet18 --batch_size 16 --epochs 5 --csv_dir ../CSVs/folds

# kevyt ajo
cd "Data_Collection_Preparation/Knee Classification"
python3 main.py --backbone resnet18 --batch_size 16 --epochs 5 --csv_dir ../CSVs/folds


# The run in which the results were made
python3 main.py --backbone resnet18 --batch_size 32 --epochs 10

