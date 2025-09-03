#!/bin/bash


# Define variables for each run
# Identifier for output dir
export WANDB_MODE="online"
export WANDB_PROJECT="GROOD"
export WANDB_API_KEY=""
export WANDB_WATCH="false" # gradients, all, false 
MARK=debug
# Merge options: "merge" (rewrite previous output dir), "pass" (don't run)
# prefer to use "merge" in debug mode, or else use "pass"
MERGE_OPTION=merge 
# Python 3.8 with CUDA 11.1  

# Initializing Directories
ckpt_dir=checkpoints_dir/
output_dir=results/
imgnet_path=imagenet_torchvision/

# export env variables
env_vars="CUDA_LAUNCH_BLOCKING=1,WANDB_MODE=$WANDB_MODE,WANDB_API_KEY=$WANDB_API_KEY,WANDB_PROJECT=$WANDB_PROJECT,WANDB_WATCH=false"

# Split by commas and export each key-value pair
IFS=',' read -ra VARS <<< "$env_vars"
for var in "${VARS[@]}"; do
    export $var
done

num_workers=4
# later do the plots
plot_grad=False 
# Option to index val instead of the training set
use_val=False
# sampling ratio for the indexing 
sampling_ratio=1.0
lam=0.9
# gradnorm requires disabling gaussian noise for best results
n_noise_samples=100
use_synthetic=False
use_proto_mean=False

use_gaussian_noise=False
use_val_ood=True
use_gradnorm=False
# task id 
# 0 to run mnist
# 1 to run cifar-10
# 2 to run cifar-100
# 3 to run imagenet using resnet
# 4 to run imagenet using mobilenet architecture
i=1

if [ "$i" -eq 0 ]; then
    echo "Running Grood on Mnist" 
    rm -rf $output_dir/mnist
    pre_layer_indx=1
    lam=0.9 
    python main.py \
    --config configs/datasets/mnist/mnist.yml \
    configs/datasets/mnist/mnist_ood.yml \
    configs/networks/lenet.yml \
    configs/pipelines/test/test_ood.yml \
    configs/preprocessors/base_preprocessor.yml \
    configs/postprocessors/groodvar.yml \
    --output_dir $output_dir \
    --exp_name mnist \
    --num_workers $num_workers \
    --network.checkpoint './checkpoints/mnist_lenet_acc99.60.ckpt' \
    --postprocessor.postprocessor_args.use_val $use_val \
    --postprocessor.postprocessor_args.lam $lam \
    --postprocessor.postprocessor_args.n_noise_samples $n_noise_samples \
    --postprocessor.postprocessor_args.sampling_ratio $sampling_ratio \
    --postprocessor.postprocessor_args.pre_layer_indx $pre_layer_indx \
    --postprocessor.postprocessor_args.plot_grad $plot_grad \
    --postprocessor.postprocessor_args.k 1 \
    --postprocessor.postprocessor_args.use_gaussian_noise $use_gaussian_noise \
    --postprocessor.postprocessor_args.use_val_ood $use_val_ood \
    --postprocessor.postprocessor_args.use_synthetic $use_synthetic \
    --postprocessor.postprocessor_args.use_proto_mean $use_proto_mean \
    --postprocessor.postprocessor_args.use_grad_norm $use_gradnorm \
    --mark ${MARK} \
    --merge_option ${MERGE_OPTION}

    python  tools/wandb/wandb_sync.py --output_dir $output_dir/mnist --exp_name=mnist
elif [ "$i" -eq 1 ]; then
    pre_layer_indx=2
    echo "Running Grood on Cifar-10"
    rm -rf $output_dir/cifar10
    python main.py \
    --config configs/datasets/cifar10/cifar10.yml \
    configs/datasets/cifar10/cifar10_ood.yml \
    configs/networks/resnet18_32x32.yml \
    configs/pipelines/test/test_ood.yml \
    configs/preprocessors/base_preprocessor.yml \
    configs/postprocessors/groodvar.yml \
    --output_dir $output_dir \
    --exp_name cifar10 \
    --num_workers $num_workers \
    --network.checkpoint './checkpoints/cifar10_resnet18_32x32_base_e100_lr0.1_default' \
    --postprocessor.postprocessor_args.use_val $use_val \
    --postprocessor.postprocessor_args.lam $lam \
    --postprocessor.postprocessor_args.n_noise_samples $n_noise_samples \
    --postprocessor.postprocessor_args.sampling_ratio $sampling_ratio \
    --postprocessor.postprocessor_args.pre_layer_indx $pre_layer_indx \
    --postprocessor.postprocessor_args.plot_grad $plot_grad \
    --postprocessor.postprocessor_args.k 1 \
    --postprocessor.postprocessor_args.use_gaussian_noise $use_gaussian_noise \
    --postprocessor.postprocessor_args.use_synthetic $use_synthetic \
    --postprocessor.postprocessor_args.use_proto_mean $use_proto_mean \
    --postprocessor.postprocessor_args.use_grad_norm $use_gradnorm \
    --mark ${MARK} \
    --merge_option ${MERGE_OPTION}

    python  tools/wandb/wandb_sync.py --output_dir $output_dir/cifar10 --exp_name=cifar10

elif [ "$i" -eq 2 ]; then
    # params for datasets with large number of classes
    pre_layer_indx=2
    echo "Running Grood on Cifar-100"
    rm -rf $output_dir/cifar100
    python main.py  \
    --config configs/datasets/cifar100/cifar100.yml \
    configs/datasets/cifar100/cifar100_ood.yml \
    configs/networks/resnet18_32x32.yml \
    configs/pipelines/test/test_ood.yml \
    configs/preprocessors/base_preprocessor.yml \
    configs/postprocessors/groodvar.yml \
    --num_workers $num_workers \
    --output_dir $output_dir \
    --exp_name cifar100 \
    --network.checkpoint './checkpoints/cifar100_resnet18_32x32_base_e100_lr0.1_default' \
    --postprocessor.postprocessor_args.use_val $use_val \
    --postprocessor.postprocessor_args.lam $lam \
    --postprocessor.postprocessor_args.n_noise_samples $n_noise_samples \
    --postprocessor.postprocessor_args.sampling_ratio $sampling_ratio \
    --postprocessor.postprocessor_args.pre_layer_indx $pre_layer_indx \
    --postprocessor.postprocessor_args.plot_grad $plot_grad \
    --postprocessor.postprocessor_args.k 1 \
    --postprocessor.postprocessor_args.use_gaussian_noise $use_gaussian_noise \
    --postprocessor.postprocessor_args.use_val_ood $use_val_ood \
    --postprocessor.postprocessor_args.use_synthetic $use_synthetic \
    --postprocessor.postprocessor_args.use_proto_mean $use_proto_mean \
    --postprocessor.postprocessor_args.use_grad_norm $use_gradnorm \
    --mark ${MARK} \
    --merge_option ${MERGE_OPTION}

    python  tools/wandb/wandb_sync.py --output_dir $output_dir/cifar100 --exp_name=cifar100

elif [ "$i" -eq 3 ]; then
    # can be 3 or 2
    pre_layer_indx=2 
    sampling_ratio=1.0
    echo "Running Grood on ImageNet ResNet-50"
    rm -rf $output_dir/imagenet_resnet50
    python main.py \
    --config configs/datasets/imagenet/imagenet.yml \
    configs/datasets/imagenet/imagenet_ood.yml \
    configs/networks/resnet50.yml \
    configs/pipelines/test/test_ood.yml \
    configs/preprocessors/base_preprocessor.yml \
    configs/postprocessors/groodvar.yml \
    --num_workers $num_workers \
    --output_dir $output_dir \
    --exp_name imagenet_resnet50 \
    --network.checkpoint './checkpoints/imagenet_res50_acc76.10.pth' \
    --postprocessor.postprocessor_args.use_val $use_val \
    --postprocessor.postprocessor_args.lam $lam \
    --postprocessor.postprocessor_args.n_noise_samples $n_noise_samples \
    --postprocessor.postprocessor_args.sampling_ratio $sampling_ratio \
    --postprocessor.postprocessor_args.pre_layer_indx $pre_layer_indx \
    --postprocessor.postprocessor_args.plot_grad $plot_grad \
    --postprocessor.postprocessor_args.k 1 \
    --postprocessor.postprocessor_args.use_gaussian_noise $use_gaussian_noise \
    --postprocessor.postprocessor_args.use_val_ood $use_val_ood \
    --postprocessor.postprocessor_args.use_synthetic $use_synthetic \
    --postprocessor.postprocessor_args.use_proto_mean $use_proto_mean \
    --postprocessor.postprocessor_args.use_grad_norm $use_gradnorm \
    --mark ${MARK} \
    --merge_option ${MERGE_OPTION}

    python  tools/wandb/wandb_sync.py --output_dir $output_dir/imagenet_resnet50 --exp_name=imagenet_resnet50

elif  [ "$i" -eq 4 ]; then
    # can be 3 or 2
    # use output of conv_proj
    pre_layer_indx=2
    sampling_ratio=0.05
    echo "Running Grood on ImageNet Vit"
    rm -rf $output_dir/imagenet_vit
    python main.py  \
    --config configs/datasets/imagenet/imagenet.yml \
    configs/datasets/imagenet/imagenet_ood.yml \
    configs/networks/vit.yml \
    configs/pipelines/test/test_ood.yml \
    configs/preprocessors/base_preprocessor.yml \
    configs/postprocessors/groodvar.yml \
    --num_workers $num_workers \
    --output_dir $output_dir \
    --exp_name imagenet_vit \
    --network.checkpoint './checkpoints/vit_b_16-c867db91.pth' \
    --postprocessor.postprocessor_args.use_val $use_val \
    --postprocessor.postprocessor_args.lam $lam \
    --postprocessor.postprocessor_args.n_noise_samples $n_noise_samples \
    --postprocessor.postprocessor_args.sampling_ratio $sampling_ratio \
    --postprocessor.postprocessor_args.pre_layer_indx $pre_layer_indx \
    --postprocessor.postprocessor_args.plot_grad $plot_grad \
    --postprocessor.postprocessor_args.k 1 \
    --postprocessor.postprocessor_args.use_gaussian_noise $use_gaussian_noise \
    --postprocessor.postprocessor_args.use_val_ood $use_val_ood \
    --postprocessor.postprocessor_args.use_synthetic $use_synthetic \
    --postprocessor.postprocessor_args.use_proto_mean $use_proto_mean \
    --postprocessor.postprocessor_args.use_grad_norm $use_gradnorm \
    --mark ${MARK} \
    --merge_option ${MERGE_OPTION}

    python  tools/wandb/wandb_sync.py --output_dir $output_dir/imagenet_vit --exp_name=imagenet_vit_ood
elif  [ "$i" -eq 5 ]; then

    # can be 3 or 2
    pre_layer_indx=2
    sampling_ratio=0.05
    echo "Running Grood on ImageNet swin"
    rm -rf $output_dir/imagenet_swin
    python main.py  \
    --config configs/datasets/imagenet/imagenet.yml \
    configs/datasets/imagenet/imagenet_ood.yml \
    configs/networks/swin.yml \
    configs/pipelines/test/test_ood.yml \
    configs/preprocessors/base_preprocessor.yml \
    configs/postprocessors/groodvar.yml \
    --num_workers $num_workers \
    --output_dir $output_dir \
    --exp_name imagenet_swin \
    --network.checkpoint './checkpoints/swin_t-704ceda3.pth' \
    --postprocessor.postprocessor_args.use_val $use_val \
    --postprocessor.postprocessor_args.lam $lam \
    --postprocessor.postprocessor_args.n_noise_samples $n_noise_samples \
    --postprocessor.postprocessor_args.sampling_ratio $sampling_ratio \
    --postprocessor.postprocessor_args.pre_layer_indx $pre_layer_indx \
    --postprocessor.postprocessor_args.plot_grad $plot_grad \
    --postprocessor.postprocessor_args.k 1 \
    --postprocessor.postprocessor_args.use_gaussian_noise $use_gaussian_noise \
    --postprocessor.postprocessor_args.use_val_ood $use_val_ood \
    --postprocessor.postprocessor_args.use_synthetic $use_synthetic \
    --postprocessor.postprocessor_args.use_proto_mean $use_proto_mean \
    --postprocessor.postprocessor_args.use_grad_norm $use_gradnorm \
    --mark ${MARK} \
    --merge_option ${MERGE_OPTION}

    python  tools/wandb/wandb_sync.py --output_dir $output_dir/imagenet_swin --exp_name=imagenet_swin_ood

elif  [ "$i" -eq 6 ]; then
    # can be 3 or 2
    # can be 3 or 2
    pre_layer_indx=2 
    sampling_ratio=1.0
    echo "Running Grood on ImageNet-200 ResNet-18"
    rm -rf $output_dir/imagenet200_resnet18
    python main.py \
    --config configs/datasets/imagenet200/imagenet200.yml \
    configs/datasets/imagenet200/imagenet200_ood.yml \
    configs/networks/resnet18_224x224.yml \
    configs/pipelines/test/test_ood.yml \
    configs/preprocessors/base_preprocessor.yml \
    configs/postprocessors/groodvar.yml \
    --num_workers $num_workers \
    --output_dir $output_dir \
    --exp_name imagenet200_resnet18 \
    --network.checkpoint './checkpoints/imagenet200_resnet18_224x224_base_e90_lr0.1_default' \
    --postprocessor.postprocessor_args.use_val $use_val \
    --postprocessor.postprocessor_args.lam $lam \
    --postprocessor.postprocessor_args.n_noise_samples $n_noise_samples \
    --postprocessor.postprocessor_args.sampling_ratio $sampling_ratio \
    --postprocessor.postprocessor_args.pre_layer_indx $pre_layer_indx \
    --postprocessor.postprocessor_args.plot_grad $plot_grad \
    --postprocessor.postprocessor_args.k 1 \
    --postprocessor.postprocessor_args.use_gaussian_noise $use_gaussian_noise \
    --postprocessor.postprocessor_args.use_val_ood $use_val_ood \
    --postprocessor.postprocessor_args.use_synthetic $use_synthetic \
    --postprocessor.postprocessor_args.use_proto_mean $use_proto_mean \
    --postprocessor.postprocessor_args.use_grad_norm $use_gradnorm \
    --mark ${MARK} \
    --merge_option ${MERGE_OPTION}

    python  tools/wandb/wandb_sync.py --output_dir $output_dir/imagenet200_resnet18 --exp_name=imagenet200_resnet18

else 
    echo "Done!"    
fi
