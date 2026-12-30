import { usePlantState } from "../../store/plantStore.ts";

export function AlarmBanner() {
  const text = usePlantState((state) => state.alarmText);
  return (
    <div id="alarm-banner" role="status" className={text ? "on" : undefined}>
      {text}
    </div>
  );
}
