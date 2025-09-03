from openood.pipelines import get_pipeline
from openood.utils import launch, setup_config
import os


def main(config):
    """Main entrance. Config is all you need to provide to run the code. Config
    should be provided in the format of YAML and can be modified with command
    line.

    Example:
        python main.py \
            --config configs/datasets/mnist_datasets.yml \
            configs/train/mnist_baseline.yml \
            --dataset.image_size 32 \
            --network res18

    Note:
        A config file is the minimum requirement.
        You don't need to add "--config_key new_value"
        if you don't have anything to modify.
    """
    # multi-seed experiments
    if os.path.isdir(config.network.checkpoint):
        main_output_dir = config.output_dir
        main_ckpt_dir = config.network.checkpoint
        for i in range(3):
            print("Running Experiment at Seed {}".format(i))
            ckpt_path = os.path.join(
                main_ckpt_dir, "s{}".format(i), "best.ckpt"
            )
            if not (os.path.isfile(ckpt_path)):
                continue
            config.output_dir = os.path.join(main_output_dir,"s{}".format(i))
            config.network.checkpoint = ckpt_path
            pipeline = get_pipeline(config)
            pipeline.run() 
    else:
        pipeline = get_pipeline(config)
        pipeline.run()


if __name__ == "__main__":

    config = setup_config()
    # generate output directory and save the full config file
    # setup_logger(config)

    # pipeline = get_pipeline(config)
    # pipeline.run()

    launch(
        main,
        config.num_gpus,
        num_machines=config.num_machines,
        machine_rank=config.machine_rank,
        dist_url="auto",
        args=(config,),
    )
