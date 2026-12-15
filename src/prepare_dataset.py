"""Convert the BUSI breast-ultrasound dataset into YOLOv8 segmentation format.

What this script does:
  1. Finds the BUSI folder (or downloads it from Kaggle if --data-root is omitted).
  2. Keeps only benign + malignant images (they have tumor masks; 'normal' has none).
  3. Drops exact duplicate images (so the same picture can't land in train AND test).
  4. Merges multiple mask files of one image into a single binary mask.
  5. Converts each mask into YOLO polygon labels (single class: 0 = tumor).
  6. Splits into train / val / test (stratified by benign vs malignant).
  7. Writes images/, labels/, data.yaml and split_manifest.csv.

Usage:
    python src/prepare_dataset.py --data-root path/to/Dataset_BUSI_with_GT --output data/busi_yolo
    python src/prepare_dataset.py --output data/busi_yolo      # downloads from Kaggle automatically
"""
import argparse
import glob
import hashlib
import os
import re
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

KAGGLE_ID='aryashah2k/breast-ultrasound-images-dataset'
TUMOR_CLASSES=['benign','malignant']  #'normal' images dont have tumor to segment

#Locating/loading the raw data
def download_busi():
    """Downloads BUSI from Kaggle (public dataset) and return the local folder """
    import kagglehub
    return kagglehub.dataset_download(KAGGLE_ID)

def find_data_root(path):
    """Return the folder that ddirectly contains benign/, malignant/ and normal/"""
    hits=glob.glob(os.path.join(path, '**', 'Dataset_BUSI_with_GT'), recursive=True)
    if hits:
        return hits[0]
    if os.path.isdir(os.path.join(path, 'benign')):
        return path
    raise FileNotFoundError(f'Could not find the BUSI class folders (benign/malignant/normal) under:{path}')

def file_md5(path):
    """Fingerprint of a file's bytes. Identical images give identical fingerprints"""
    with open(path,'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def build_dataframe(data_root):
    """One row per image (all 3 classes): paths, mask paths, size and file fingerprint"""
    rows=[]
    for cls in ['benign', 'malignant', 'normal']:
        for img_path in sorted(glob.glob(os.path.join(data_root,cls,'*.png'))):
            if '_mask' in os.path.basename(img_path):
                continue
            masks=sorted(glob.glob(img_path[:-4]+'_mask*.png'))
            h,w=cv2.imread(img_path).shape[:2]
            rows.append(dict(cls=cls, image=img_path,masks=masks,n_masks=len(masks),h=h,w=w,md5=file_md5(img_path)))
    return pd.DataFrame(rows)

def load_segmentation_table(data_root,drop_dublicates=True):
    """Table of images usable for segmentation (benign/malignant with at least one mask)"""
    df=build_dataframe(data_root)
    df=df[df.cls.isin(TUMOR_CLASSES) & (df.n_masks>0)]
    if drop_dublicates:
        before=len(df)
        df=df.drop_dublicates(subset='md5',keep='first') 
        print(f'Dropped {before-len(df)} ecsact dublicate image(s)')
        return df.reset_index(drop=True)

#Mask -> YOLO polygon conversion
def merge_masks(mask_paths,shape):
    """Union of all mask files of one image to a single binary mask (values 0 or 255)"""
    merged=np.zeros(shape,dtype=np.uint8)
    for mp in mask_paths:
        m=cv2.imread(mp,cv2.IMREAD_GRAYSCALE)
        if m.shape!=tuple(shape):
            m=cv2.resize(m,(shape[1],shape[0]), interpolation=cv2.INTER_NEAREST)
        # np.maximum = union: a pixel is tumor if ANY of the masks marks it
        merged=np.maximum(merged, (m>127).astype(np.uint8)*255)
    return merged

def mask_to_yolo_polygons(mask,min_area=30):
    """Binary mask -> list of YOLO label lines: 'class x1 y1 x2 y2...' (coords normalized 0-1)"""
    h,w=mask.shape
    # findContours traces the outline of every white blob; RETR_EXTERNAL ignores holes inside blobs
    contours,_=cv2.findContours(mask,cv2.RETR_external,cv2.CHAIN_APPROX_SIMPLE)
    lines=[]
    for c in contours:
        if cv2.contourArea(c)<min_area or len(c)<3: #ignore tiny noise blobs
            continue
        pts=c.reshape(-1,2).astype(float)
        pts[:,0]/=w #normalize x by the image width
        pts[:,1]/=h #normalize y by the image height
        lines.append('0'+''.join(f'{v:.6f}' for v in pts.flatten())) 
    return lines

def make_stem(cls,img_path):
    """Short, safe filename such as 'benign_12' from 'benign (12).png'"""
    num = re.search(r"\((\d+)\)", os.path.basename(img_path))
    suffix = num.group(1) if num else re.sub(r"[^A-Za-z0-9]", "", os.path.basename(img_path)[:-4])
    return f'{cls}_{suffix}'

def write_split(split_df,split,output):
    """Write images=YOLO label files for one split:return manifest rows"""
    img_dir = os.path.join(output, "images", split)
    lbl_dir = os.path.join(output, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    manifest = []
    for _, r in split_df.iterrows():
        img = cv2.imread(r.image)
        lines = mask_to_yolo_polygons(merge_masks(r.masks, img.shape[:2]))
        if not lines:  # mask had no usable region, so there is nothing to learn from
            print(f"  skipped (no polygon): {r.image}")
            continue
        stem = make_stem(r.cls, r.image)
        cv2.imwrite(os.path.join(img_dir, stem + ".png"), img)
        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))
        manifest.append(dict(split=split, stem=stem, cls=r.cls, md5=r.md5,
                             n_polygons=len(lines), source_image=r.image))
    return manifest

#Main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None, help="Folder with benign/, malignant/, normal/ (omit to download)")
    p.add_argument("--output", default="data/busi_yolo", help="Where to write the YOLO dataset")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--keep-duplicates", action="store_true", help="Do not remove exact duplicate images")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw = args.data_root if args.data_root else download_busi()
    data_root = find_data_root(raw)
    print("Using data root:", data_root)

    df = load_segmentation_table(data_root, drop_duplicates=not args.keep_duplicates)
    print(df.cls.value_counts().to_string())

    # Stratified split keeps the benign/malignant ratio the same in every split
    holdout = args.val_frac + args.test_frac
    train_df, temp_df = train_test_split(df, test_size=holdout, stratify=df.cls, random_state=args.seed)
    val_df, test_df = train_test_split(temp_df, test_size=args.test_frac / holdout,
                                       stratify=temp_df.cls, random_state=args.seed)

    manifest = []
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        manifest += write_split(part, name, args.output)

    # data.yaml tells Ultralytics where the data is; the absolute path avoids 'dataset not found' errors
    with open(os.path.join(args.output, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(args.output)}\ntrain: images/train\nval: images/val\n"
                f"test: images/test\nnames:\n  0: tumor\n")

    man = pd.DataFrame(manifest)
    man.to_csv(os.path.join(args.output, "split_manifest.csv"), index=False)
    print("\nImages per split and class:")
    print(pd.crosstab(man.split, man.cls).to_string())
    print(f"\nDone. Dataset written to {args.output}")


if __name__ == "__main__":
    main()




































