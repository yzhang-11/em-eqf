from .registry import ModelBuilder


@ModelBuilder.register("reg_baselines")
class RegressionBaselinesBuilder(ModelBuilder):
    def __call__(self, args, device):
        from src.models.regression_baselines import RegressionBaselines
        return RegressionBaselines(args).to(device)


@ModelBuilder.register("reg_attnpl")
class RegressorAttnPlBuilder(ModelBuilder):
    def __call__(self, args, device):
        from src.models.transformer import Transformer_ST
        from src.models.input_adapters import SM_T_InputAdapter
        from src.models.task_model import TaskModel
        from src.models.heads import TaskHead
        from src.models.base_model import BaseModel
        from src.models.extractors.attention_pooling import AttentionPoolingExtractor
        encoder = Transformer_ST(
            d_model=args.d_model,
            d_rnn=args.d_rnn,
            d_inner=args.d_inner,
            n_layers=args.n_layers,
            n_head=args.n_head,
            d_k=args.d_k,
            d_v=args.d_v,
            dropout=args.t_dropout,
            device=device,
            dim=args.dim,
            attn_type=args.attn_type,
            dropout_post_rnn=getattr(args, 'rnn_dropout', 0),
        )

        input_adapter = SM_T_InputAdapter()
        base_model = BaseModel(encoder=encoder, input_adapter=input_adapter, device=device)

        extractor = AttentionPoolingExtractor(
            input_dim=3 * args.d_model,
            hidden_dim=3 * args.d_model,
            device=device
        )

        head = TaskHead(
            input_dim=3 * args.d_model,
            output_dim=1,  # For regression, output is typically a single continuous value
            head_type="mlp",
            hidden_layers=args.mlp_hdw,
            dropout=args.mlp_dropout,
            device=device
        )

        return TaskModel(
            base_model=base_model,
            extractor=extractor,
            head=head,
            final_activation=None  # No activation for regression output (just raw value)
        )


@ModelBuilder.register("reg_mixer_attnpl_t")
class RegMixerAttnPlTBuilder(ModelBuilder):
    def __call__(self, args, device):
            if getattr(args, "persistence_residual", False):
                raise ValueError("Legacy additive-model checkpoint/config. Retrain with regression_target: persistence_residual.")
            from src.models.input_adapters import MixerAdapter
            from .mixer_readout import build_mixer_readout
            from src.models.task_model import TaskModel
            from src.models.mamba.mixer_seq import MixerModel
            from src.models.heads import TaskHead
            from src.models.layers.revin import RevIN
            import torch

            encoder = MixerModel(**args.mixer_model_config, device=device, dtype=torch.float32).to(device)
            # Optional RevIN for magnitude normalization at adapter stage
            revin_layer = RevIN(num_features=1) if getattr(args, 'revin', False) else None
            adapter = MixerAdapter(args, revin_layer=revin_layer)
            base_model, extractor, head_input_dim = build_mixer_readout(encoder, adapter, args, device)

            head = TaskHead(
                input_dim=head_input_dim,
                output_dim=args.mlp_out,
                head_type="mlp",
                hidden_layers=args.mlp_hdw,
                dropout=args.mlp_dropout,
                device=device
            )

            # Pass the same RevIN to TaskModel for denorm of outputs

            model = TaskModel(
                base_model=base_model,
                extractor=extractor,
                head=head,
                final_activation=None,
                revin_layer=revin_layer
            )
            # Configure optional training-time magnitude noise augmentation
            setattr(model, 'mag_noise_std', getattr(args, 'mag_noise_std', 0.0))
            setattr(model, 'mag_noise_type', getattr(args, 'mag_noise_type', 'gaussian'))
            return model


@ModelBuilder.register("reg_rnn")
class RegRnnTBuilder(ModelBuilder):
    def __call__(self, args, device):
        from src.models.base_model import BaseModel
        from src.models.task_model import TaskModel
        from src.models.extractors.last_step import LastStepExtractor
        from src.models.heads import TaskHead
        from src.models.input_adapters import RTPPTaskInputAdapter
        from src.models.rnn_encoder import RNNEncoder, RNNEncoderWrapper

        input_adapter = RTPPTaskInputAdapter(args)
        encoder_core = RNNEncoder(
            input_dim=len(input_adapter.features_input_keys),
            hidden_dim=getattr(args, "d_model", 64),
            num_layers=getattr(args, "num_rnn_layers", 1),
            rnn_type=getattr(args, "rnn_type", "lstm"),
            dropout=getattr(args, "rnn_dropout", 0.0),
            bidirectional=bool(getattr(args, "bidirectional", False)),
        )
        encoder = RNNEncoderWrapper(encoder_core)
        base_model = BaseModel(encoder=encoder, input_adapter=input_adapter, device=device)
        extractor = LastStepExtractor()
        head = TaskHead(
            input_dim=encoder.output_dim,
            output_dim=args.mlp_out,
            head_type="mlp",
            hidden_layers=args.mlp_hdw,
            dropout=args.mlp_dropout,
            device=device,
        )
        model = TaskModel(
            base_model=base_model,
            extractor=extractor,
            head=head,
            final_activation=None,
        )
        setattr(model, 'mag_noise_std', getattr(args, 'mag_noise_std', 0.0))
        setattr(model, 'mag_noise_type', getattr(args, 'mag_noise_type', 'gaussian'))
        return model
