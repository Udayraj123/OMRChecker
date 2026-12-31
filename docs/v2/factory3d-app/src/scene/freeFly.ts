/**
 * Game-style free camera: mouse look plus WASD / QE movement.
 *
 * Pure helpers (`lookAngles`, `moveAxes`, `flyDisplacement`) hold the maths;
 * `createFreeFly` wires them to a camera and the DOM. Leaving fly mode hands
 * the camera back to OrbitControls without a jump.
 */
import * as THREE from "three";
import { keyboardTargetIsEditable } from "../ui/uiChrome.ts";

const FLY_BASE_SPEED = 9;
const FLY_SPRINT_FACTOR = 3;
const FLY_MIN_SPEED = 1;
const FLY_MAX_SPEED = 60;
/** Per-second rate at which velocity chases its target; higher = snappier. */
const FLY_RESPONSIVENESS = 9;
const LOOK_SENSITIVITY = 0.0022;
const MAX_PITCH = Math.PI * 0.49;
const MIN_HEIGHT = 0.3;
const ORBIT_HANDOFF_DISTANCE = 8;

export type MoveAxes = Record<"forward" | "right" | "up", number>;

const KEY_AXES: Readonly<
  Record<string, readonly [keyof MoveAxes, number] | undefined>
> = Object.freeze({
  w: ["forward", 1],
  s: ["forward", -1],
  d: ["right", 1],
  a: ["right", -1],
  e: ["up", 1],
  q: ["up", -1],
  " ": ["up", 1],
  c: ["up", -1],
});

/** Apply a mouse delta to yaw/pitch; pitch is clamped short of straight up/down. */
export function lookAngles(
  yaw: number,
  pitch: number,
  deltaX: number,
  deltaY: number,
  sensitivity = LOOK_SENSITIVITY,
) {
  return {
    yaw: yaw - deltaX * sensitivity,
    pitch: Math.max(-MAX_PITCH, Math.min(MAX_PITCH, pitch - deltaY * sensitivity)),
  };
}

/** Movement axes (-1..1 each) from the set of held lower-case keys. */
export function moveAxes(heldKeys: Iterable<string>): MoveAxes {
  const axes = { forward: 0, right: 0, up: 0 };
  for (const key of heldKeys) {
    const entry = KEY_AXES[key];
    if (entry) axes[entry[0]] = Math.max(-1, Math.min(1, axes[entry[0]] + entry[1]));
  }
  return axes;
}

/**
 * Target velocity: forward follows the view direction, right stays horizontal,
 * up is world-up. Diagonals are not faster than straight lines.
 */
export function flyVelocity(yaw: number, pitch: number, axes: MoveAxes, speed: number) {
  const forward = new THREE.Vector3(
    -Math.sin(yaw) * Math.cos(pitch),
    Math.sin(pitch),
    -Math.cos(yaw) * Math.cos(pitch),
  );
  const right = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
  const move = new THREE.Vector3()
    .addScaledVector(forward, axes.forward)
    .addScaledVector(right, axes.right)
    .addScaledVector(new THREE.Vector3(0, 1, 0), axes.up);
  if (move.lengthSq() === 0) return move;
  return move.normalize().multiplyScalar(speed);
}

/** Ease `current` toward `target` independent of frame rate (exponential decay). */
export function smoothVelocity(
  current: THREE.Vector3,
  target: THREE.Vector3,
  deltaSeconds: number,
  responsiveness: number,
) {
  const blend = 1 - Math.exp(-responsiveness * Math.max(deltaSeconds, 0));
  return current.lerp(target, blend);
}

/** A DOM listener that can be attached on enter and detached on exit. */
interface Listening {
  add(): void;
  remove(): void;
}

function onWindow<K extends keyof WindowEventMap>(
  name: K,
  handler: (event: WindowEventMap[K]) => void,
): Listening {
  return {
    add: () => {
      window.addEventListener(name, handler);
    },
    remove: () => {
      window.removeEventListener(name, handler);
    },
  };
}

function onElement<K extends keyof HTMLElementEventMap>(
  element: HTMLElement,
  name: K,
  handler: (event: HTMLElementEventMap[K]) => void,
  options?: AddEventListenerOptions,
): Listening {
  return {
    add: () => {
      element.addEventListener(name, handler, options);
    },
    remove: () => {
      element.removeEventListener(name, handler, options);
    },
  };
}

export function createFreeFly({
  camera,
  orbit,
  domElement,
  onChange = () => undefined,
}: {
  camera: THREE.PerspectiveCamera;
  orbit: { target: THREE.Vector3; enabled: boolean; update: () => void };
  domElement: HTMLElement;
  onChange?: (active: boolean) => void;
}) {
  let active = false;
  let yaw = 0;
  let pitch = 0;
  let speed = FLY_BASE_SPEED;
  let sprint = false;
  let dragging = false;
  const held = new Set<string>();
  const velocity = new THREE.Vector3();

  function applyRotation() {
    camera.rotation.set(pitch, yaw, 0, "YXZ");
  }

  function lookBy(deltaX: number, deltaY: number) {
    ({ yaw, pitch } = lookAngles(yaw, pitch, deltaX, deltaY));
    applyRotation();
  }

  function onMouseMove(event: MouseEvent) {
    if (document.pointerLockElement === domElement || dragging) {
      lookBy(event.movementX || 0, event.movementY || 0);
    }
  }
  function onPointerDown(event: PointerEvent) {
    dragging = true;
    if (event.pointerType === "mouse" && domElement.requestPointerLock) {
      void domElement.requestPointerLock();
    }
  }
  function onPointerUp() {
    dragging = false;
  }
  function onWheel(event: WheelEvent) {
    event.preventDefault();
    const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;
    speed = Math.min(FLY_MAX_SPEED, Math.max(FLY_MIN_SPEED, speed * factor));
  }
  function onKeyDown(event: KeyboardEvent) {
    if (keyboardTargetIsEditable(event.target) || event.ctrlKey || event.metaKey) {
      return;
    }
    sprint = event.shiftKey;
    const key = event.key.toLowerCase();
    if (key in KEY_AXES) {
      held.add(key);
      event.preventDefault();
    }
  }
  function onKeyUp(event: KeyboardEvent) {
    sprint = event.shiftKey;
    held.delete(event.key.toLowerCase());
  }
  function onBlur() {
    held.clear();
    sprint = false;
    dragging = false;
  }

  const listeners = [
    onWindow("mousemove", onMouseMove),
    onWindow("pointerup", onPointerUp),
    onWindow("keydown", onKeyDown),
    onWindow("keyup", onKeyUp),
    onWindow("blur", onBlur),
    onElement(domElement, "pointerdown", onPointerDown),
    onElement(domElement, "wheel", onWheel, { passive: false }),
  ];

  function enter() {
    if (active) return;
    active = true;
    const direction = camera.getWorldDirection(new THREE.Vector3());
    yaw = Math.atan2(-direction.x, -direction.z);
    pitch = Math.asin(Math.max(-1, Math.min(1, direction.y)));
    applyRotation();
    orbit.enabled = false;
    for (const listener of listeners) listener.add();
    onChange(true);
  }

  function exit() {
    if (!active) return;
    active = false;
    held.clear();
    velocity.set(0, 0, 0);
    dragging = false;
    for (const listener of listeners) listener.remove();
    if (document.pointerLockElement === domElement) document.exitPointerLock();
    const direction = camera.getWorldDirection(new THREE.Vector3());
    orbit.target
      .copy(camera.position)
      .addScaledVector(direction, ORBIT_HANDOFF_DISTANCE);
    orbit.enabled = true;
    orbit.update();
    onChange(false);
  }

  function update(deltaSeconds: number) {
    if (!active) return;
    const seconds = Math.min(deltaSeconds, 0.1);
    const wanted = flyVelocity(
      yaw,
      pitch,
      moveAxes(held),
      speed * (sprint ? FLY_SPRINT_FACTOR : 1),
    );
    smoothVelocity(velocity, wanted, seconds, FLY_RESPONSIVENESS);
    camera.position.addScaledVector(velocity, seconds);
    camera.position.y = Math.max(MIN_HEIGHT, camera.position.y);
  }

  return {
    isActive: () => active,
    /** True for keys fly mode owns while active (so playback shortcuts stay quiet). */
    handlesKey: (key: string) => active && String(key).toLowerCase() in KEY_AXES,
    toggle: () => {
      if (active) exit();
      else enter();
    },
    enter,
    exit,
    update,
  };
}
