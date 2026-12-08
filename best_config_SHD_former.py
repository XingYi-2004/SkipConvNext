import datetime

from spikingjelly.activation_based import surrogate


class Config:
    ################################################
    #            General configuration             #
    ################################################
    debug = False
    # dataset could be set to either 'shd', 'ssc' or 'gsc', change datasets_path accordingly.
    dataset = 'shd'
    datasets_path = 'Datasets/SHD'
    log_dir = './logs/logging/shd/'
    log_dir_test = './logs/logging/testing'

    seed = 312  # 312 42 3407 0 10086 114514+-5 3112
    gpu = 0
    model_type = 'spikconvnext'
    block_type = 'asr'

    distribute = False

    spike_mode = "lif"
    time_step = 10
    n_bins = 5

    epochs = 500
    n_warmup = 10

    attention_window = 20

    batch_size = 256  # 128 => 256 => 512
    # dropout_l control the first layer
    dropout_l = 0.1
    # dropout_p control the layers in attention
    dropout_p = 0.1
    # MLP_RATIO
    mlp_ratio = 1
    #
    split_ratio = 2

    ############################
    #        USE Module        #
    ############################

    use_bn = True
    use_aug = True
    use_dp = True
    use_dw_bias = False

    ############################
    #          RPBN            #
    ############################
    warm = 0
    step = 9600

    ############################
    #          Augment         #
    ############################
    #    TimeNeurons_mask Aug  #
    TN_mask_aug_proba = 0.5
    time_mask_proportion = 0.2
    neuron_mask_size = 20

    backend = 'cupy'
    attn_mode = 'v2'
    kernel_size = 31
    depths = 1
    bias = True

    t_max = 40  # 40
    lr_w = 0.01
    weight_decay = 0.01

    # Learning rate scheduler configuration
    scheduler_type = 'cosine'  # 'cosine', 'step', 'exponential', 'plateau', 'onecycle', 'none'
    # For StepLR
    step_size = 30
    gamma = 0.1
    # For ReduceLROnPlateau
    plateau_patience = 10
    plateau_factor = 0.5
    # For OneCycleLR
    max_lr = 0.02
    pct_start = 0.3
    n_inputs = 700 // n_bins
    n_hidden_neurons_list = [128]
    n_hidden_neurons = 128
    n_outputs = 20 if dataset == 'shd' else 35

    num_heads = 8

    loss = 'sum'  # 'mean', 'max', 'spike_count', 'sum'
    loss_fn = 'CEloss'

    init_tau = 2.0 if spike_mode == "plif" else 2.0  # LIF
    v_threshold = 1.0  # LIF
    gate_v_threshold = 1.0  # LIF
    v_reset = 0.5
    alpha = 5.0
    surrogate_function = surrogate.ATan(alpha=alpha)
    detach_reset = True
    init_w_method = 'kaiming_uniform'
    max_len = 126
    use_padding = False
    norm_type = "bn"

    gate_kernel_size = 7  # 门控卷积核大小，不宜过大，依靠 dilation 扩大感受野
    dilation_rates = [1, 4, 7]  # 膨胀率组合，根据数据时序长度调整
    reduction = 8

    ############################
    #     Neuron Type Config   #
    ############################
    neuron_type = 'lif'  # 'lif', 'adlif', 'seadlif', 'lite_adlif'
    # AdLIF-specific parameters (only used when neuron_type != 'lif')
    adlif_tau_u_range = [1.0, 5.0]
    adlif_tau_w_range = [5.0, 50.0]
    adlif_q = 1.0
    adlif_a_range = [0.0, 1.0]
    adlif_b_range = [0.0, 2.0]
    adlif_thr = 1.0
    adlif_train_thr = False
    adlif_train_tau = 'interpolation'  # 'interpolation', 'interpolationExpSigmoid', 'fixed'
    adlif_alpha = 5.0
    adlif_c = 0.4
    adlif_compile = False
    adlif_unroll = 10
    adlif_dt = 1.0

    ################################################
    #                Optimization                  #
    ################################################
    optimizer_w = 'adamw'
    optimizer_pos = 'adamw'

    ################################################
    #                    Save                      #
    ################################################
    current_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_name = model_type
    run_info = (
        f'||{dataset}||{depths}depths||{time_step}ms||bins={n_bins}||lr_w={lr_w}||heads={num_heads}'
    )
    wandb_run_name = run_name + f'||seed={seed}' + run_info
    # # REPL is going to be replaced with best_acc or best_loss for best model according to validation accuracy or loss
    save_model_path = f'{wandb_run_name}_REPL_{current_time}.pt'
    make_plot = False
