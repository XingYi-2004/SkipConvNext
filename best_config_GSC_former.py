import datetime

from spikingjelly.activation_based import surrogate


class Config:
    ################################################
    #            General configuration             #
    ################################################
    debug = False

    # dataset could be set to either 'shd', 'ssc' or 'gsc', change datasets_path accordingly.
    dataset = 'gsc'
    datasets_path = 'Datasets/GSC'
    log_dir = './logs/logging/gsc/'
    log_dir_test = './logs/logging/testing'

    seed = 312  # 312 42 3407 0 10086 114514+-5 3112

    gpu = 3
    model_type = 'spikconvnext'
    block_type = 'asr2'

    distribute = False

    spike_mode = "lif"

    # Spectrogram
    window_size = 256
    hop_length = 80
    n_mels = 140

    attention_window = 20

    depths = 4
    batch_size = 1024

    # dropout_l control the first layer
    dropout_l = 0.1
    # dropout_p control the layers in attention
    dropout_p = 0.1

    # MLP_RATIO
    mlp_ratio = 4
    # SPLIT_RATIO
    split_ratio = 1
    ############################
    #        USE Module        #
    ############################
    use_bn = True
    use_aug = True
    use_dp = True
    use_dw_bias = False

    ############################
    #          Augment         #
    ############################

    #  SpecAugment #
    mF = 1
    F = 10
    mT = 1
    pS = 0.25

    backend = 'cupy'
    attn_mode = 'v2'
    kernel_size = 31
    bias = True

    epochs = 300
    n_warmup = 0
    t_max = 40
    lr_w = 2e-3
    weight_decay = 5e-3

    # Learning rate scheduler configuration
    scheduler_type = 'step'  # 'cosine', 'step', 'exponential', 'plateau', 'onecycle', 'none'
    # For StepLR
    step_size = 30
    gamma = 0.1
    # For ReduceLROnPlateau
    plateau_patience = 10
    plateau_factor = 0.5
    # For OneCycleLR
    max_lr = 5e-3
    pct_start = 0.3

    n_inputs = n_mels
    n_hidden_neurons_list = [256]
    n_hidden_neurons = 256
    n_outputs = 20 if dataset == 'shd' else 35
    num_heads = 16

    loss = 'sum'  # 'mean', 'max', 'spike_count', 'sum'
    loss_fn = 'CEloss'  # 'SmoothCEloss', 'CEloss'

    init_tau = 2.0 if spike_mode == "plif" else 2.0  # LIF
    v_threshold = 1.0  # LIF
    v_reset = 0.5
    gate_v_threshold = 1.0  # LIF
    alpha = 5.0

    surrogate_function = surrogate.ATan(alpha=alpha)
    detach_reset = True

    gate_kernel_size = 7  # 门控卷积核大小，不宜过大，依靠 dilation 扩大感受野
    dilation_rates = [1, 4, 7]  # 膨胀率组合，根据数据时序长度调整
    reduction = 8
    routing_pooling = 'max'  # 'max' preserves KWS transient energy; 'rms' is smoother.
    branch_neuron_type = 'plif'
    branch_tau_step = 1.5
    scrmlp_expansion_ratio = 2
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
    run_info = f'||{dataset}||{depths}depths||{window_size}ms||bins={hop_length}||lr_w={lr_w}||heads={num_heads}'
    wandb_run_name = run_name + f'||seed={seed}' + run_info
    # # REPL is going to be replaced with best_acc or best_loss for best model according to validation accuracy or loss
    save_model_path = f'{wandb_run_name}_REPL_{current_time}.pt'
    make_plot = True
