from __future__ import annotations

import copy
import json
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests


class ComfyUIError(RuntimeError):
    pass


class ComfyUIClient:
    """Cliente síncrono y estrictamente secuencial para ComfyUI."""

    def __init__(
        self,
        endpoint: str,
        workflow_path: str | Path,
        timeout_sec: float = 900,
        poll_interval_sec: float = 1.0,
    ):
        self.endpoint = endpoint.rstrip("/") + "/"
        self.workflow_path = Path(workflow_path)
        self.timeout_sec = timeout_sec
        self.poll_interval_sec = poll_interval_sec
        self.client_id = str(uuid.uuid4())
        self.workflow = json.loads(self.workflow_path.read_text(encoding="utf-8"))

    def health(self) -> bool:
        try:
            response = requests.get(urljoin(self.endpoint, "system_stats"), timeout=5)
            return response.ok
        except requests.RequestException:
            return False

    def _node_ids_by_class(self, prompt: dict[str, Any], class_type: str) -> list[str]:
        return [node_id for node_id, node in prompt.items() if node.get("class_type") == class_type]

    def _set_single(self, prompt: dict[str, Any], class_type: str, field: str, value: Any) -> None:
        node_ids = self._node_ids_by_class(prompt, class_type)
        if not node_ids:
            raise ComfyUIError(f"El workflow no contiene el nodo {class_type}")
        prompt[node_ids[0]]["inputs"][field] = value

    def build_prompt(
        self,
        *,
        prompt_text: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg: float,
        sampler: str,
        scheduler_internal: str,
        seed: int,
        model: str,
        clip: str,
        vae: str,
        filename_prefix: str,
    ) -> dict[str, Any]:
        prompt = copy.deepcopy(self.workflow)
        self._set_single(prompt, "TextEncodeQwenImage21", "prompt", prompt_text)
        self._set_single(prompt, "TextEncodeQwenImage21", "negative_prompt", negative_prompt)
        self._set_single(prompt, "EmptyLatentImage", "width", int(width))
        self._set_single(prompt, "EmptyLatentImage", "height", int(height))
        self._set_single(prompt, "RandomNoise", "noise_seed", int(seed))
        self._set_single(prompt, "KSamplerSelect", "sampler_name", sampler)
        self._set_single(prompt, "CFGGuider", "cfg", float(cfg))
        self._set_single(prompt, "BasicScheduler", "steps", int(steps))
        self._set_single(prompt, "BasicScheduler", "scheduler", scheduler_internal)
        self._set_single(prompt, "UNETLoader", "unet_name", model)
        self._set_single(prompt, "CLIPLoader", "clip_name", clip)
        self._set_single(prompt, "VAELoader", "vae_name", vae)
        for class_type in ("SaveImage", "SaveImageAdvanced"):
            node_ids = self._node_ids_by_class(prompt, class_type)
            if node_ids:
                prompt[node_ids[0]]["inputs"]["filename_prefix"] = filename_prefix
                break
        return prompt

    def free_memory(self, unload_models: bool = True, free_memory: bool = True) -> None:
        response = requests.post(
            urljoin(self.endpoint, "free"),
            json={"unload_models": unload_models, "free_memory": free_memory},
            timeout=10,
        )
        if not response.ok:
            raise ComfyUIError(f"ComfyUI no aceptó la liberación de memoria ({response.status_code})")

    def queue_prompt(self, prompt: dict[str, Any]) -> str:
        payload = {"prompt": prompt, "client_id": self.client_id}
        response = requests.post(urljoin(self.endpoint, "prompt"), json=payload, timeout=30)
        if not response.ok:
            raise ComfyUIError(f"ComfyUI rechazó el prompt ({response.status_code}): {response.text[:1200]}")
        data = response.json()
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise ComfyUIError(f"ComfyUI no devolvió prompt_id: {data}")
        return prompt_id

    def wait_for_outputs(self, prompt_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.timeout_sec
        last_error: str | None = None
        while time.monotonic() < deadline:
            response = requests.get(urljoin(self.endpoint, f"history/{prompt_id}"), timeout=15)
            if response.ok:
                history = response.json()
                item = history.get(prompt_id)
                if item:
                    status = item.get("status") or {}
                    if status.get("status_str") == "error" or status.get("completed") is False and status.get("messages"):
                        last_error = json.dumps(status, ensure_ascii=False)[:1500]
                    outputs = item.get("outputs") or {}
                    if outputs:
                        return outputs
                    if last_error:
                        raise ComfyUIError(f"ComfyUI terminó con error: {last_error}")
            time.sleep(self.poll_interval_sec)
        raise ComfyUIError(f"Timeout esperando la imagen {prompt_id} tras {self.timeout_sec} s")

    def download_first_image(self, outputs: dict[str, Any], output_path: str | Path) -> Path:
        image_ref: dict[str, Any] | None = None
        for node_output in outputs.values():
            images = node_output.get("images") or []
            if images:
                image_ref = images[0]
                break
        if not image_ref:
            raise ComfyUIError(f"ComfyUI no devolvió imágenes en outputs: {outputs}")
        params = {
            "filename": image_ref["filename"],
            "subfolder": image_ref.get("subfolder", ""),
            "type": image_ref.get("type", "output"),
        }
        response = requests.get(urljoin(self.endpoint, "view"), params=params, timeout=60)
        if not response.ok:
            raise ComfyUIError(f"No se pudo descargar la imagen de ComfyUI ({response.status_code})")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(response.content)
        return output_path

    def generate_image(
        self,
        *,
        prompt_text: str,
        output_path: str | Path,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg: float,
        sampler: str,
        scheduler_internal: str,
        seed: int,
        model: str,
        clip: str,
        vae: str,
        filename_prefix: str,
        overwrite: bool = False,
    ) -> Path:
        output_path = Path(output_path)
        if output_path.exists() and not overwrite:
            return output_path
        prompt = self.build_prompt(
            prompt_text=prompt_text,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            sampler=sampler,
            scheduler_internal=scheduler_internal,
            seed=seed,
            model=model,
            clip=clip,
            vae=vae,
            filename_prefix=filename_prefix,
        )
        prompt_id = self.queue_prompt(prompt)
        outputs = self.wait_for_outputs(prompt_id)
        return self.download_first_image(outputs, output_path)
