# Noise Experiment
###S3DIS PointNext
DATASET="S3DIS"
BACKBONE="PointNext"


# if [ "$DATASET" = "S3DIS" ]; then
#     B=14
# elif [ "$DATASET" = "ScanNet" ]; then
#     B=2
# else
#     echo "Unknown dataset: $DATASET"
#     exit 1
# fi

B=20

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointnext_l.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointnext-l.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/noise_robustness/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0.02 \
    --sampling z_order \
    2>&1 | tee "${EXPERIMENT_DIR}/${BACKBONE}_z_order_alpha_0.txt"

exit 0 
###S3DIS PointNext
DATASET="S3DIS"
BACKBONE="PointNext"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointnext_l.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointnext-l.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0 \
    --sampling z_order \
    2>&1 | tee "${EXPERIMENT_DIR}/${BACKBONE}_z_order_alpha_0.txt"



exit 0
### ScanNet PointNext:
DATASET="ScanNet"
BACKBONE="PointNext"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/scannet_pointnext_63acc.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnext-l-1.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0.2 \
    --sampling z_order \
    --experiment_folder "${EXPERIMENT_DIR}/details" \
    2>&1 | tee "${EXPERIMENT_DIR}/${BACKBONE}_z_order_alpha_0.txt"


exit 0
###S3DIS PointNext
DATASET="S3DIS"
BACKBONE="PointVector"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

# CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointnext_l.pth"
# CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointnext-l.yaml"
CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointvector.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointvector-l-2.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details_"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0.01 \
    --sampling z_order \
    --experiment_folder "${EXPERIMENT_DIR}/details" \
    2>&1 | tee "/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/parakande_tests/s3dis_pointvector_alpha_0.01"


exit 0


###S3DIS PointNext
DATASET="ScanNet"
BACKBONE="PointNext"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/scannet_pointnext_63acc.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnext-l-1.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details_"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0.2 \
    --sampling z_order \
    --experiment_folder "${EXPERIMENT_DIR}/details_" \
    2>&1 | tee "/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/parakande_tests/scannet_pointnext_alpha_0.2"



exit 0


### ScanNet PointNext:
DATASET="ScanNet"
BACKBONE="PointNet++"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/pointne++_scannet_47.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnet++.yaml"
#CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/scannet_pointnext_63acc.pth"
#CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnext-l-1.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0.2 \
    --sampling z_order \
    --experiment_folder "${EXPERIMENT_DIR}/details" \
    2>&1 | tee "${EXPERIMENT_DIR}/${BACKBONE}_z_order_alpha_pointnet++_0.2_bucket_3.txt"


exit 0

###S3DIS PointNext
DATASET="ScanNet"
BACKBONE="PointNext"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/pointne++_scannet_47.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnet++.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details_"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0 \
    --sampling z_order \
    --experiment_folder "${EXPERIMENT_DIR}/details_" 

exit 0

### ScanNet PointNext:
DATASET="ScanNet"
BACKBONE="PointNext"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/scannet_pointnext_63acc.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnext-l-1.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"




###S3DIS PointNext
DATASET="S3DIS"
BACKBONE="PointNext"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointnext_l.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointnext-l.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0 \
    --sampling z_order \
    --experiment_folder "${EXPERIMENT_DIR}/details" \
    2>&1 | tee "${EXPERIMENT_DIR}/${BACKBONE}_z_order_alpha_0.txt"




### S3DIS PointVector:
DATASET="S3DIS"
BACKBONE="PointVector"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointvector.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointvector-l-2.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0 \
    --sampling z_order \
    --experiment_folder "${EXPERIMENT_DIR}/details" \
    2>&1 | tee "${EXPERIMENT_DIR}/${BACKBONE}_z_order_alpha_0.txt"


### ScanNet PointNext:
DATASET="ScanNet"
BACKBONE="PointNext"

if [ "$DATASET" = "S3DIS" ]; then
    B=14
elif [ "$DATASET" = "ScanNet" ]; then
    B=2
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/scannet_pointnext_63acc.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnext-l-1.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Create directories if they do not exist
mkdir -p "${EXPERIMENT_DIR}/details"

CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
    mode=test --pretrained_path $CHECKPOINT \
    --alpha 0 \
    --sampling z_order \
    --experiment_folder "${EXPERIMENT_DIR}/details" \
    2>&1 | tee "${EXPERIMENT_DIR}/${BACKBONE}_z_order_alpha_0.txt"





exit 0




















### S3DIS PointVector:
CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointvector.pth"
B=14
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointvector-l-2.yaml"
CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
 mode=test --pretrained_path $CHECKPOINT \
 --alpha 0 \
 --sampling z_order \
 --experiment_folder /mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/S3DIS/PointVector/details \
 tee /mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/S3DIS/PointVector/PointVector_z_order_alpha_0.txt 


### SCanNet PointNext:
CHECKPOINT="CHECKPOINT='/mnt/clientshare/samadi/research/DGNet/checkpoints/scannet_pointnext_63acc.pth"
B=2
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnext-l-1.yaml"
CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B \
 mode=test --pretrained_path $CHECKPOINT \
 --alpha 0 \
 --sampling z_order \
 --experiment_folder /mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/SCanNet/PointNext/details \
 tee /mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/SCanNet/PointNext/PointNext_z_order_alpha_0.txt 













#Original Text:

#CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointvector.pth"
#CHECKPOINT='/mnt/clientshare/samadi/research/DGNet/checkpoints/scannet_pointnext_63acc.pth'
#B=14
#CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointvector-l-2.yaml"
#CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnext-l-1.yaml"
#CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh $CFG wandb.use_wandb=False b_val=$B mode=test --pretrained_path $CHECKPOINT  --experiment_folder /mnt/clientshare/samadi/research/DGNet/experiments/pointvector/z_order 2>&1 | tee /mnt/clientshare/samadi/research/DGNet/experiments/pointvector/z_order/very_temp.txt
