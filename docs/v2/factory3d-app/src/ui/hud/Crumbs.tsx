import { Fragment } from "react";
import { crumbsOf, type Crumb } from "../../domain/location.ts";
import { usePlantState } from "../../store/plantStore.ts";
import { usePlantActions } from "../actionsContext.ts";
import { useBesideFaceplate } from "./useBesideFaceplate.ts";

export function CrumbTrail({
  crumbs,
  onPick,
}: {
  crumbs: readonly Crumb[];
  onPick: (depth: number) => void;
}) {
  const last = crumbs.length - 1;
  return crumbs.map((crumb, index) =>
    index === last ? (
      <span key={index}>{crumb.label}</span>
    ) : (
      <Fragment key={index}>
        <button
          type="button"
          data-depth={index}
          onClick={(event) => {
            event.currentTarget.blur();
            onPick(index);
          }}
        >
          {crumb.label}
        </button>
        <span> / </span>
      </Fragment>
    ),
  );
}

export function Crumbs() {
  const location = usePlantState((state) => state.location);
  const actions = usePlantActions();
  return (
    <div id="crumbs" style={useBesideFaceplate()}>
      <CrumbTrail
        crumbs={crumbsOf(location)}
        onPick={(depth) => actions?.drillToCrumb(depth)}
      />
    </div>
  );
}
