import { useCallback } from "react";

/** A callback ref keeping the object in `map` under `key` while it is mounted. */
export function useRegistered<T>(map: Map<string, T>, key: string | null) {
  return useCallback(
    (object: T | null) => {
      if (!object || key === null) return undefined;
      map.set(key, object);
      return () => {
        map.delete(key);
      };
    },
    [map, key],
  );
}
