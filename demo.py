from original import *
import shutil, glob, os, logging
from easyfuncs import download_from_url, CachedModels
from rvc.modules.uvr5.modules import uvr, list_uvr5_models
from rvc.modules.uvr5 import catalog as uvr_catalog
def configure_logging_libs(debug=False):
    modules = [
      "numba",
      "httpx",
      "markdown_it",
      "faiss",
    ]
    try:
        for module in modules:
            logging.getLogger(module).setLevel(logging.WARNING)
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = "3" if not debug else "1"

    except Exception as error:
        pass
configure_logging_libs()


os.makedirs("dataset",exist_ok=True)
model_library = CachedModels()

with gr.Blocks(title="🔊",theme=gr.themes.Base(primary_hue="rose",neutral_hue="zinc")) as app:
    with gr.Row():
        gr.HTML("<img  src='file=a.png' alt='image'>")
    with gr.Tabs():
        with gr.TabItem("Inference"):
            with gr.Row():
                voice_model = gr.Dropdown(label="Model Voice", choices=sorted(names), value=lambda:sorted(names)[0] if len(sorted(names)) > 0 else '', interactive=True)
                refresh_button = gr.Button("Refresh", variant="primary")
                spk_item = gr.Slider(
                    minimum=0,
                    maximum=2333,
                    step=1,
                    label="Speaker ID",
                    value=0,
                    visible=False,
                    interactive=True,
                )
                vc_transform0 = gr.Number(
                    label="Pitch", 
                    value=0
                )
                but0 = gr.Button(value="Convert", variant="primary")
            with gr.Row():
                with gr.Column():
                    with gr.Row():
                        dropbox = gr.File(label="Drop your audio here & hit the Reload button.")
                    with gr.Row():
                        record_button=gr.Audio(sources="microphone", label="OR Record audio.", type="filepath")
                    with gr.Row():
                        paths_for_files = lambda path:[os.path.abspath(os.path.join(path, f)) for f in os.listdir(path) if os.path.splitext(f)[1].lower() in ('.mp3', '.wav', '.flac', '.ogg')]
                        input_audio0 = gr.Dropdown(
                            label="Input Path",
                            value=paths_for_files('audios')[0] if len(paths_for_files('audios')) > 0 else '',
                            choices=paths_for_files('audios'), # Only show absolute paths for audio files ending in .mp3, .wav, .flac or .ogg
                            allow_custom_value=True
                        )
                    with gr.Row():
                        audio_player = gr.Audio()
                        input_audio0.change(
                            inputs=[input_audio0],
                            outputs=[audio_player],
                            fn=lambda path: {"value":path,"__type__":"update"} if os.path.exists(path) else None
                        )
                        record_button.stop_recording(
                            fn=lambda audio:audio, #TODO save wav lambda
                            inputs=[record_button], 
                            outputs=[input_audio0])
                        dropbox.upload(
                            fn=lambda audio:audio.name,
                            inputs=[dropbox], 
                            outputs=[input_audio0])
                with gr.Column():
                    with gr.Accordion("Change Index", open=False):
                        file_index2 = gr.Dropdown(
                            label="Change Index",
                            choices=sorted(index_paths),
                            interactive=True,
                            value=sorted(index_paths)[0] if len(sorted(index_paths)) > 0 else ''
                        )
                        index_rate1 = gr.Slider(
                            minimum=0,
                            maximum=1,
                            label="Index Strength",
                            value=0.5,
                            interactive=True,
                        )
                    vc_output2 = gr.Audio(label="Output")
                    with gr.Accordion("General Settings", open=False):
                        f0method0 = gr.Radio(
                            label="Method",
                            choices=["pm", "harvest", "crepe", "rmvpe"]
                            if config.dml == False
                            else ["pm", "harvest", "rmvpe"],
                            value="rmvpe",
                            interactive=True,
                        )
                        filter_radius0 = gr.Slider(
                            minimum=0,
                            maximum=7,
                            label="Breathiness Reduction (Harvest only)",
                            value=3,
                            step=1,
                            interactive=True,
                        )
                        resample_sr0 = gr.Slider(
                            minimum=0,
                            maximum=48000,
                            label="Resample",
                            value=0,
                            step=1,
                            interactive=True,
                            visible=False
                        )
                        rms_mix_rate0 = gr.Slider(
                            minimum=0,
                            maximum=1,
                            label="Volume Normalization",
                            value=0,
                            interactive=True,
                        )
                        protect0 = gr.Slider(
                            minimum=0,
                            maximum=0.5,
                            label="Breathiness Protection (0 is enabled, 0.5 is disabled)",
                            value=0.33,
                            step=0.01,
                            interactive=True,
                        )
                        if voice_model != None: vc.get_vc(voice_model.value,protect0,protect0)
                    file_index1 = gr.Textbox(
                        label="Index Path",
                        interactive=True,
                        visible=False#Not used here
                    )
                    refresh_button.click(
                        fn=change_choices,
                        inputs=[],
                        outputs=[voice_model, file_index2],
                        api_name="infer_refresh",
                    )
                    refresh_button.click(
                        fn=lambda:{"choices":paths_for_files('audios'),"__type__":"update"}, #TODO check if properly returns a sorted list of audio files in the 'audios' folder that have the extensions '.wav', '.mp3', '.ogg', or '.flac'
                        inputs=[],
                        outputs = [input_audio0],   
                    )
                    refresh_button.click(
                        fn=lambda:{"value":paths_for_files('audios')[0],"__type__":"update"} if len(paths_for_files('audios')) > 0 else {"value":"","__type__":"update"}, #TODO check if properly returns a sorted list of audio files in the 'audios' folder that have the extensions '.wav', '.mp3', '.ogg', or '.flac'
                        inputs=[],
                        outputs = [input_audio0],   
                    )
            with gr.Row():
                f0_file = gr.File(label="F0 Path", visible=False)
            with gr.Row():
                vc_output1 = gr.Textbox(label="Information", placeholder="Welcome!",visible=False)
                but0.click(
                    vc.vc_single,  
                    [
                        spk_item,
                        input_audio0,
                        vc_transform0,
                        f0_file,
                        f0method0,
                        file_index1,
                        file_index2,
                        index_rate1,
                        filter_radius0,
                        resample_sr0,
                        rms_mix_rate0,
                        protect0,
                    ],
                    [vc_output1, vc_output2],
                    api_name="infer_convert",
                )  
                voice_model.change(
                    fn=vc.get_vc,
                    inputs=[voice_model, protect0, protect0],
                    outputs=[spk_item, protect0, protect0, file_index2, file_index2],
                    api_name="infer_change_voice",
                )
        with gr.TabItem("Download Models"):
            with gr.Row():
                url_input = gr.Textbox(label="URL to model", value="",placeholder="https://...", scale=6)
                name_output = gr.Textbox(label="Save as", value="",placeholder="MyModel",scale=2)
                url_download = gr.Button(value="Download Model",scale=2)
                url_download.click(
                    inputs=[url_input,name_output],
                    outputs=[url_input],
                    fn=download_from_url,
                )
            with gr.Row():
                model_browser = gr.Dropdown(choices=list(model_library.models.keys()),label="OR Search Models (Quality UNKNOWN)",scale=5)
                download_from_browser = gr.Button(value="Get",scale=2)
                download_from_browser.click(
                    inputs=[model_browser],
                    outputs=[model_browser],
                    fn=lambda model: download_from_url(model_library.models[model],model),
                )
        with gr.TabItem("Vocal Separation"):
            uvr_entries = uvr_catalog.fetch_catalog()
            with gr.Row():
                uvr_model = gr.Dropdown(
                    label="Separation model",
                    choices=uvr_catalog.model_choices(uvr_entries),
                    value=uvr_catalog.default_model(uvr_entries),
                    interactive=True,
                    allow_custom_value=True,
                    scale=4,
                )
                uvr_download = gr.Button("Download model", scale=1)
                uvr_refresh = gr.Button("Refresh list", scale=1)
            uvr_details = gr.Markdown(
                uvr_catalog.describe_model(uvr_catalog.default_model(uvr_entries), uvr_entries)
            )
            uvr_format = gr.Dropdown(
                label="Output format",
                choices=["wav", "flac", "mp3", "m4a"],
                value="wav",
                interactive=True,
            )
            uvr_agg = gr.Slider(
                minimum=0, maximum=20, step=1, value=10, label="Aggressiveness (VR models only)"
            )
            with gr.Row():
                uvr_input_dir = gr.Textbox(label="Input folder", value="audios")
                uvr_upload = gr.File(label="Or upload tracks", file_count="multiple")
            with gr.Row():
                uvr_vocal_dir = gr.Textbox(label="Vocals output folder", value="output/uvr5_vocals")
                uvr_ins_dir = gr.Textbox(label="Instrumentals output folder", value="output/uvr5_ins")
            uvr_button = gr.Button("Separate", variant="primary")
            uvr_info = gr.Textbox(label="Status", interactive=False)

            def run_uvr(model, fmt, agg, in_dir, uploads, vocal_dir, ins_dir):
                uploaded = [f.name if hasattr(f, "name") else f for f in (uploads or [])]
                return uvr(model, in_dir, vocal_dir, uploaded, ins_dir, agg, fmt)

            def model_choices_update(message, selected=None):
                entries = uvr_catalog.fetch_catalog()
                selected = uvr_catalog.normalize_model_name(selected) if selected is not None else None
                update = gr.update(choices=uvr_catalog.model_choices(entries))
                if selected is not None:
                    update = gr.update(choices=uvr_catalog.model_choices(entries), value=selected)
                details = uvr_catalog.describe_model(selected, entries) if selected else gr.update()
                return message, update, details

            def refresh_list(current):
                entries = uvr_catalog.fetch_catalog(refresh=True)
                return gr.update(choices=uvr_catalog.model_choices(entries)), uvr_catalog.describe_model(current, entries)

            def show_details(model):
                return uvr_catalog.describe_model(model, uvr_catalog.fetch_catalog())

            def download_selected(model):
                message = uvr_catalog.download_model(model)
                return model_choices_update(message, selected=model)

            uvr_button.click(
                run_uvr,
                [uvr_model, uvr_format, uvr_agg, uvr_input_dir, uvr_upload, uvr_vocal_dir, uvr_ins_dir],
                uvr_info,
                api_name="vocal_separation",
            )
            uvr_model.change(show_details, [uvr_model], [uvr_details])
            uvr_download.click(download_selected, [uvr_model], [uvr_info, uvr_model, uvr_details])
            uvr_refresh.click(refresh_list, [uvr_model], [uvr_model, uvr_details])

        with gr.TabItem("Leaderboard"):
            gr.Markdown(
                "Scores are SDR (dB, higher is better) from the audio-separator model list. "
                "Mean SDR is the average over the model's stems. Click a row to select the model."
            )
            lb_entries = uvr_catalog.fetch_catalog()
            lb_types = ["All"] + sorted({e["type"] for e in lb_entries})
            with gr.Row():
                lb_type = gr.Dropdown(label="Type", choices=lb_types, value="All", interactive=True, scale=1)
                lb_search = gr.Textbox(label="Search", placeholder="e.g. karaoke, roformer, 4_HP", scale=3)
                lb_refresh = gr.Button("Refresh list", scale=1)
            lb_rows = uvr_catalog.leaderboard_rows(lb_entries)
            lb_table = gr.Dataframe(
                headers=uvr_catalog.LEADERBOARD_HEADERS,
                value=lb_rows,
                interactive=False,
            )
            lb_rows_state = gr.State(lb_rows)
            with gr.Row():
                lb_pick = gr.Textbox(label="Selected model file", interactive=False, scale=3)
                lb_get = gr.Button("Download selected", variant="primary", scale=1)
            lb_status = gr.Textbox(label="Status", interactive=False)

            def filter_leaderboard(model_type, search):
                entries = uvr_catalog.fetch_catalog()
                rows = uvr_catalog.leaderboard_rows(entries, model_type=model_type, search=search)
                return gr.update(value=rows), rows

            def select_row(rows, evt: gr.SelectData):
                index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                if rows and 0 <= index < len(rows):
                    return rows[index][1]
                return ""

            def download_from_leaderboard(filename):
                message = uvr_catalog.download_model(filename)
                entries = uvr_catalog.fetch_catalog()
                rows = uvr_catalog.leaderboard_rows(entries)
                return (
                    message,
                    gr.update(value=rows),
                    rows,
                    gr.update(choices=uvr_catalog.model_choices(entries), value=filename),
                )

            def refresh_leaderboard():
                entries = uvr_catalog.fetch_catalog(refresh=True)
                rows = uvr_catalog.leaderboard_rows(entries)
                return gr.update(value=rows), rows

            lb_type.change(filter_leaderboard, [lb_type, lb_search], [lb_table, lb_rows_state])
            lb_search.change(filter_leaderboard, [lb_type, lb_search], [lb_table, lb_rows_state])
            lb_table.select(select_row, [lb_rows_state], [lb_pick])
            lb_get.click(
                download_from_leaderboard,
                [lb_pick],
                [lb_status, lb_table, lb_rows_state, uvr_model],
            )
            lb_refresh.click(refresh_leaderboard, [], [lb_table, lb_rows_state])

        with gr.TabItem("Train"):
            with gr.Row():
                with gr.Column():
                    training_name = gr.Textbox(label="Name your model", value="My-Voice",placeholder="My-Voice")
                    np7 = gr.Slider(
                        minimum=0,
                        maximum=config.n_cpu,
                        step=1,
                        label="Number of CPU processes used to extract pitch features",
                        value=int(np.ceil(config.n_cpu / 1.5)),
                        interactive=True,
                    )
                    sr2 = gr.Radio(
                        label="Sampling Rate",
                        choices=["40k", "32k"],
                        value="32k",
                        interactive=True,
                        visible=False
                    )
                    if_f0_3 = gr.Radio(
                        label="Will your model be used for singing? If not, you can ignore this.",
                        choices=[True, False],
                        value=True,
                        interactive=True,
                        visible=False
                    )
                    version19 = gr.Radio(
                        label="Version",
                        choices=["v1", "v2"],
                        value="v2",
                        interactive=True,
                        visible=False,
                    )
                    dataset_folder = gr.Textbox(
                        label="dataset folder", value='dataset'
                    )
                    easy_uploader = gr.Files(label="Drop your audio files here",file_types=['audio'])
                    but1 = gr.Button("1. Process", variant="primary")
                    info1 = gr.Textbox(label="Information", value="",visible=True)
                    easy_uploader.upload(inputs=[dataset_folder],outputs=[],fn=lambda folder:os.makedirs(folder,exist_ok=True))
                    easy_uploader.upload(
                        fn=lambda files,folder: [shutil.copy2(f.name,os.path.join(folder,os.path.split(f.name)[1])) for f in files] if folder != "" else gr.Warning('Please enter a folder name for your dataset'),
                        inputs=[easy_uploader, dataset_folder], 
                        outputs=[])
                    gpus6 = gr.Textbox(
                        label="Enter the GPU numbers to use separated by -, (e.g. 0-1-2)",
                        value=gpus,
                        interactive=True,
                        visible=F0GPUVisible,
                    )
                    gpu_info9 = gr.Textbox(
                        label="GPU Info", value=gpu_info, visible=F0GPUVisible
                    )
                    spk_id5 = gr.Slider(
                        minimum=0,
                        maximum=4,
                        step=1,
                        label="Speaker ID",
                        value=0,
                        interactive=True,
                        visible=False
                    )
                    but1.click(
                        preprocess_dataset,
                        [dataset_folder, training_name, sr2, np7],
                        [info1],
                        api_name="train_preprocess",
                    ) 
                with gr.Column():
                    f0method8 = gr.Radio(
                        label="F0 extraction method",
                        choices=["rmvpe", "rmvpe_gpu"],
                        value="rmvpe_gpu",
                        interactive=True,
                    )
                    gpus_rmvpe = gr.Textbox(
                        label="GPU numbers to use separated by -, (e.g. 0-1-2)",
                        value="%s-%s" % (gpus, gpus),
                        interactive=True,
                        visible=F0GPUVisible,
                    )
                    but2 = gr.Button("2. Extract Features", variant="primary")
                    info2 = gr.Textbox(label="Information", value="", max_lines=8)
                    f0method8.change(
                        fn=change_f0_method,
                        inputs=[f0method8],
                        outputs=[gpus_rmvpe],
                    )
                    but2.click(
                        extract_f0_feature,
                        [
                            gpus6,
                            np7,
                            f0method8,
                            if_f0_3,
                            training_name,
                            version19,
                            gpus_rmvpe,
                        ],
                        [info2],
                        api_name="train_extract_f0_feature",
                    )
                with gr.Column():
                    total_epoch11 = gr.Slider(
                        minimum=2,
                        maximum=1000,
                        step=1,
                        label="Epochs (more epochs may improve quality but takes longer)",
                        value=150,
                        interactive=True,
                    )
                    but4 = gr.Button("3. Train Index", variant="primary")
                    but3 = gr.Button("4. Train Model", variant="primary")
                    info3 = gr.Textbox(label="Information", value="", max_lines=10)
                    with gr.Accordion(label="General Settings", open=False):
                        gpus16 = gr.Textbox(
                            label="GPUs separated by -, (e.g. 0-1-2)",
                            value="0",
                            interactive=True,
                            visible=True
                        )
                        save_epoch10 = gr.Slider(
                            minimum=1,
                            maximum=50,
                            step=1,
                            label="Weight Saving Frequency",
                            value=25,
                            interactive=True,
                        )
                        batch_size12 = gr.Slider(
                            minimum=1,
                            maximum=40,
                            step=1,
                            label="Batch Size",
                            value=default_batch_size,
                            interactive=True,
                        )
                        if_save_latest13 = gr.Radio(
                            label="Only save the latest model",
                            choices=["yes", "no"],
                            value="yes",
                            interactive=True,
                            visible=False
                        )
                        if_cache_gpu17 = gr.Radio(
                            label="If your dataset is UNDER 10 minutes, cache it to train faster",
                            choices=["yes", "no"],
                            value="no",
                            interactive=True,
                        )
                        if_save_every_weights18 = gr.Radio(
                            label="Save small model at every save point",
                            choices=["yes", "no"],
                            value="yes",
                            interactive=True,
                        )
                        with gr.Accordion(label="Change pretrains", open=False):
                            pretrained = lambda sr, letter: [os.path.abspath(os.path.join('assets/pretrained_v2', file)) for file in os.listdir('assets/pretrained_v2') if file.endswith('.pth') and sr in file and letter in file]
                            pretrained_G14 = gr.Dropdown(
                                label="pretrained G",
                                # Get a list of all pretrained G model files in assets/pretrained_v2 that end with .pth
                                choices = pretrained(sr2.value, 'G'),
                                value=pretrained(sr2.value, 'G')[0] if len(pretrained(sr2.value, 'G')) > 0 else '',
                                interactive=True,
                                visible=True
                            )
                            pretrained_D15 = gr.Dropdown(
                                label="pretrained D",
                                choices = pretrained(sr2.value, 'D'),
                                value= pretrained(sr2.value, 'D')[0] if len(pretrained(sr2.value, 'G')) > 0 else '',
                                visible=True,
                                interactive=True
                            )
                    with gr.Row():
                        download_model = gr.Button('5.Download Model')
                    with gr.Row():
                        model_files = gr.Files(label='Your Model and Index file can be downloaded here:')
                        download_model.click(
                            fn=lambda name: os.listdir(f'assets/weights/{name}') + glob.glob(f'logs/{name.split(".")[0]}/added_*.index'),
                            inputs=[training_name], 
                            outputs=[model_files, info3])
                    with gr.Row():
                        sr2.change(
                            change_sr2,
                            [sr2, if_f0_3, version19],
                            [pretrained_G14, pretrained_D15],
                        )
                        version19.change(
                            change_version19,
                            [sr2, if_f0_3, version19],
                            [pretrained_G14, pretrained_D15, sr2],
                        )
                        if_f0_3.change(
                            change_f0,
                            [if_f0_3, sr2, version19],
                            [f0method8, pretrained_G14, pretrained_D15],
                        )
                    with gr.Row():
                        but5 = gr.Button("1 Click Training", variant="primary", visible=False)
                        but3.click(
                            click_train,
                            [
                                training_name,
                                sr2,
                                if_f0_3,
                                spk_id5,
                                save_epoch10,
                                total_epoch11,
                                batch_size12,
                                if_save_latest13,
                                pretrained_G14,
                                pretrained_D15,
                                gpus16,
                                if_cache_gpu17,
                                if_save_every_weights18,
                                version19,
                            ],
                            info3,
                            api_name="train_start",
                        )
                        but4.click(train_index, [training_name, version19], info3)
                        but5.click(
                            train1key,
                            [
                                training_name,
                                sr2,
                                if_f0_3,
                                dataset_folder,
                                spk_id5,
                                np7,
                                f0method8,
                                save_epoch10,
                                total_epoch11,
                                batch_size12,
                                if_save_latest13,
                                pretrained_G14,
                                pretrained_D15,
                                gpus16,
                                if_cache_gpu17,
                                if_save_every_weights18,
                                version19,
                                gpus_rmvpe,
                            ],
                            info3,
                            api_name="train_start_all",
                        )

    # Training and preprocessing handlers are generators (they yield progress),
    # which Gradio only runs through the event queue.
    app.queue(concurrency_count=4, max_size=32)

    if config.iscolab:
        app.launch(share=True, allowed_paths=[os.getcwd()])
    else:
        app.launch(
            server_name="0.0.0.0",
            inbrowser=not config.noautoopen,
            server_port=config.listen_port,
            quiet=True,
            allowed_paths=[os.getcwd()],
        )
