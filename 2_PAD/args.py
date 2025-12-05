# args.py

# komentoriviargumentit PAD-puolelle

import argparse

def get_args():
    parser = argparse.ArgumentParser(description='Model training options')

    parser.add_argument('--backbone', type=str, default='resnet18',
                        choices=['resnet18', 'resnet34', 'resnet50'],)
    # Käyttäjä voi valita, mitä ResNet-verkkoa käytetään mallin runkona.

    parser.add_argument('--csv_dir', type=str, default='../../data/PAD-UFES_20')     # kansio jossa foldit ovat
    # Hakemisto, josta CSV-data ladataan.

    parser.add_argument('--num_classes', type=int, default=7) 
    # Luokkien määrä 7 HAM-10000 datassa

    parser.add_argument('--batch_size', type=int, default=32,
                        choices=[16, 32, 64])
    # Mini-batchin koko mallin harjoituksessa.

    parser.add_argument('--lr', type=float, default=1e-3,)
    # Oppimisnopeus (learning rate).

    parser.add_argument('--epochs', type=int, default=10,)
    # Epochien määrä
    
    # parser.add_argument('--out_dir', type=str, default='sessions' )
    # Hakemisto, johon mallin tulokset/tarkistuspisteet tallennetaan.

    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                    help='Directory where training checkpoints are saved')
    # checkpoints

    parser.add_argument('--report_dir', type=str, default='reports',
                        help='Directory where evaluation reports are saved')
    # reports

    parser.add_argument('--patience', type=int, default=5,
                    help='Early stopping patience (epochs)')
    # montako epochia odotetaan parannusta

    parser.add_argument('--min_delta', type=float, default=0.0,
                    help='Minimum improvement to reset early stopping counter')
    # kuinka paljon val-lossin pitää parantua

    return parser.parse_args()
