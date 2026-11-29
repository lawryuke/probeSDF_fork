import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

function release(model) {
  model?.traverse((node) => {
    node.geometry?.dispose();
    if (node.material) node.material.dispose();
  });
}

export default function Viewer({ url }) {
  const host = useRef(null),
    state = useRef(null);
  const [wire, setWire] = useState(false),
    [error, setError] = useState("");
  const wireRef = useRef(false);
  useEffect(() => {
    const el = host.current;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setError(
        "Este dispositivo no pudo iniciar WebGL. Puedes descargar la malla.",
      );
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x142a29);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8796a1, 1.8));
    const light = new THREE.DirectionalLight(0xffffff, 2);
    light.position.set(3, 5, 4);
    scene.add(light);
    const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    const resize = new ResizeObserver(() => {
      renderer.setSize(el.clientWidth, el.clientHeight);
      camera.aspect = el.clientWidth / Math.max(1, el.clientHeight);
      camera.updateProjectionMatrix();
    });
    resize.observe(el);
    state.current = { renderer, scene, camera, controls, model: null };
    renderer.setAnimationLoop(() => {
      controls.update();
      renderer.render(scene, camera);
    });
    return () => {
      resize.disconnect();
      renderer.setAnimationLoop(null);
      release(state.current.model);
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      state.current = null;
    };
  }, []);
  useEffect(() => {
    const s = state.current;
    if (!s || !url) return;
    let cancelled = false;
    setError("");
    new GLTFLoader().load(
      url,
      ({ scene: model }) => {
        if (cancelled) {
          release(model);
          return;
        }
        const sphere = new THREE.Box3()
          .setFromObject(model)
          .getBoundingSphere(new THREE.Sphere());
        if (!s.model) {
          const r = Math.max(sphere.radius, 0.001);
          s.controls.target.copy(sphere.center);
          s.camera.position
            .copy(sphere.center)
            .add(new THREE.Vector3(0, 0.25, 3.2).multiplyScalar(r));
          s.camera.near = r / 100;
          s.camera.far = r * 100;
          s.camera.updateProjectionMatrix();
        } else {
          s.scene.remove(s.model);
          release(s.model);
        }
        model.traverse((n) => {
          if (n.isMesh) n.material.wireframe = wireRef.current;
        });
        s.model = model;
        s.scene.add(model);
      },
      undefined,
      () => {
        if (!cancelled) setError("No se pudo abrir la vista 3D.");
      },
    );
    return () => {
      cancelled = true;
    };
  }, [url]);
  return (
    <>
      <div className="viewport" ref={host} />
      <div className="tools">
        <label>
          <input
            type="checkbox"
            checked={wire}
            onChange={(e) => {
              wireRef.current = e.target.checked;
              setWire(e.target.checked);
              state.current?.model?.traverse((n) => {
                if (n.isMesh) n.material.wireframe = e.target.checked;
              });
            }}
          />{" "}
          Mostrar triángulos
        </label>
        <span>Arrastra para girar</span>
      </div>
      {error && <p role="alert">{error}</p>}
    </>
  );
}
