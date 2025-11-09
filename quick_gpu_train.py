import os
from libs import train_text_scorer

def main():
    root = r"x:\VLMOD\MonoMulti3D-ROPE\train\jsons"
    print("Quick GPU check: training 1 epoch on 100 files")
    save = train_text_scorer(
        root,
        epochs=1,
        lr=1e-3,
        neg_per_pos=4,
        file_limit=100,
        save_path=os.path.join('.', 'text_scorer.pt')
    )
    print("Model saved to:", save)

if __name__ == "__main__":
    main()