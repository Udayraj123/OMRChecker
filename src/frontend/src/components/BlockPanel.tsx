/**
 * Draft editor for one production-schema field block.
 */

import { useEffect, useState, type CSSProperties } from 'react';
import {
  buildSequentialFieldLabels,
  missingFieldBlockInputs,
  parseFieldLabelsInput,
  readFieldBlockDraft,
  type FieldBlockDraft,
  type FieldDetectionType,
} from '../layout/patchTemplate';
import type { LayoutFieldBlock } from '../types/layout';

interface BlockPanelProps {
  block: LayoutFieldBlock | null;
  rawBlock: Record<string, unknown> | null;
  detectionTypes: string[];
  bubbleFieldTypes: string[];
  templateOrigin: [number, number] | null;
  onApplyDraft: (draft: FieldBlockDraft) => void;
}

function numberValue(value: string): number | undefined {
  return value === '' ? undefined : Number(value);
}

function draftFromRawBlock(
  blockName: string,
  rawBlock: Record<string, unknown>,
): FieldBlockDraft {
  return readFieldBlockDraft(
    { fieldBlocks: { [blockName]: rawBlock } },
    blockName,
  );
}

export function BlockPanel({
  block,
  rawBlock,
  detectionTypes,
  bubbleFieldTypes,
  templateOrigin,
  onApplyDraft,
}: BlockPanelProps) {
  const [draft, setDraft] = useState<FieldBlockDraft | null>(null);
  const [labelsInput, setLabelsInput] = useState('');
  const [labelsError, setLabelsError] = useState('');
  const [sequencePrefix, setSequencePrefix] = useState('q');
  const [sequenceStart, setSequenceStart] = useState('1');
  const [sequenceCount, setSequenceCount] = useState('');

  useEffect(() => {
    if (!block || !rawBlock) {
      setDraft(null);
      return;
    }
    const nextDraft = draftFromRawBlock(block.name, rawBlock);
    setDraft(nextDraft);
    setLabelsInput(nextDraft.fieldLabels.join('\n'));
    setLabelsError('');
    setSequenceCount(String(block.fields.length));
  }, [block?.name, rawBlock]);

  if (!block || !draft) {
    return (
      <aside style={styles.panel}>
        <div style={styles.title}>Block</div>
        <p style={styles.hint}>Select a field-block group on the canvas.</p>
        <p style={styles.hint}>
          Tuning tip: set <code>outputs.show_image_level</code> to 4-6 in
          config.json for debug stacks. Drag blocks to fix regional misreads;
          prefer measured origins over freeform bubble edits.
        </p>
      </aside>
    );
  }

  const setNumber = (
    key: 'bubblesGap' | 'labelsGap',
    value: string,
  ) => {
    setDraft({ ...draft, [key]: numberValue(value) });
  };
  const setBubbleDimension = (index: 0 | 1, value: string) => {
    const dimensions: [number | undefined, number | undefined] = [
      draft.bubbleDimensions?.[0],
      draft.bubbleDimensions?.[1],
    ];
    dimensions[index] = numberValue(value);
    setDraft({
      ...draft,
      bubbleDimensions:
        dimensions[0] === undefined || dimensions[1] === undefined
          ? undefined
          : [dimensions[0], dimensions[1]],
    });
  };
  const setScanDimension = (index: 0 | 1, value: string) => {
    const dimensions: [number | undefined, number | undefined] = [
      draft.scanZone?.dimensions?.[0],
      draft.scanZone?.dimensions?.[1],
    ];
    dimensions[index] = numberValue(value);
    setDraft({
      ...draft,
      scanZone: {
        ...draft.scanZone,
        dimensions:
          dimensions[0] === undefined || dimensions[1] === undefined
            ? undefined
            : [dimensions[0], dimensions[1]],
      },
    });
  };
  const setMargin = (
    side: 'top' | 'right' | 'bottom' | 'left',
    value: string,
  ) => {
    setDraft({
      ...draft,
      scanZone: {
        ...draft.scanZone,
        margins: {
          ...draft.scanZone?.margins,
          [side]: numberValue(value),
        },
      },
    });
  };
  const handleLabelsChange = (value: string) => {
    setLabelsInput(value);
    try {
      setDraft({ ...draft, fieldLabels: parseFieldLabelsInput(value) });
      setLabelsError('');
    } catch (error) {
      setLabelsError(
        error instanceof Error ? error.message : 'Invalid field labels',
      );
    }
  };
  const handleBuildSequence = () => {
    try {
      const fieldLabels = buildSequentialFieldLabels(
        sequencePrefix,
        Number(sequenceStart),
        Number(sequenceCount),
      );
      setLabelsInput(fieldLabels.join('\n'));
      setDraft({ ...draft, fieldLabels });
      setLabelsError('');
    } catch (error) {
      setLabelsError(
        error instanceof Error ? error.message : 'Invalid sequence',
      );
    }
  };

  const isBubble = draft.fieldDetectionType === 'BUBBLES_THRESHOLD';
  const missing = missingFieldBlockInputs(draft);
  const typeOptions = Array.from(
    new Set([draft.fieldDetectionType, ...detectionTypes]),
  );
  const bubbleOptions = Array.from(
    new Set(
      draft.bubbleFieldType
        ? [draft.bubbleFieldType, ...bubbleFieldTypes]
        : bubbleFieldTypes,
    ),
  );

  return (
    <aside style={styles.panel}>
      <div style={styles.title}>{block.name}</div>
      <dl style={styles.dl}>
        <dt>Origin</dt>
        <dd>
          {templateOrigin
            ? `${templateOrigin[0]}, ${templateOrigin[1]}`
            : '—'}
        </dd>
        <dt>Bounding box</dt>
        <dd>
          {(block.bounding_box_origin ?? ['?', '?']).join(', ')} ·{' '}
          {(block.bounding_box_dimensions ?? ['?', '?']).join('×')}
        </dd>
        <dt>Expanded fields</dt>
        <dd>{block.fields.length}</dd>
      </dl>
      <div style={styles.form}>
        <label style={styles.label}>
          Detector
          <select
            style={styles.input}
            value={draft.fieldDetectionType}
            onChange={(event) =>
              setDraft({
                ...draft,
                fieldDetectionType: event.target.value as FieldDetectionType,
              })
            }
          >
            {typeOptions.map((type) => (
              <option key={type} value={type}>
                {type}
              </option>
            ))}
          </select>
        </label>
        <label style={styles.label}>
          Field labels
          <textarea
            style={styles.textarea}
            value={labelsInput}
            rows={4}
            placeholder={'q1..20\nsectionA'}
            onChange={(event) => handleLabelsChange(event.target.value)}
          />
        </label>
        <span style={styles.hint}>
          One label or range per line, or paste a JSON string array.
        </span>
        <fieldset style={styles.fieldset}>
          <legend>Build sequence</legend>
          <span style={styles.row}>
            <input
              style={styles.input}
              aria-label="Label prefix"
              value={sequencePrefix}
              placeholder="prefix"
              onChange={(event) => setSequencePrefix(event.target.value)}
            />
            <input
              style={styles.input}
              aria-label="Label start"
              value={sequenceStart}
              placeholder="start"
              onChange={(event) => setSequenceStart(event.target.value)}
            />
            <input
              style={styles.input}
              aria-label="Label count"
              value={sequenceCount}
              placeholder="count"
              onChange={(event) => setSequenceCount(event.target.value)}
            />
          </span>
          <button
            type="button"
            style={styles.secondaryButton}
            onClick={handleBuildSequence}
          >
            Use sequence
          </button>
        </fieldset>
        <label style={styles.label}>
          Label gap
          <input
            style={styles.input}
            type="number"
            value={draft.labelsGap ?? ''}
            onChange={(event) => setNumber('labelsGap', event.target.value)}
          />
        </label>
        {isBubble ? (
          <>
            <label style={styles.label}>
              Bubble type
              <select
                style={styles.input}
                value={draft.bubbleFieldType ?? ''}
                onChange={(event) =>
                  setDraft({
                    ...draft,
                    bubbleFieldType: event.target.value || undefined,
                  })
                }
              >
                <option value="">Select a bubble type</option>
                {bubbleOptions.map((type) => (
                  <option key={type} value={type}>
                    {type}
                  </option>
                ))}
              </select>
            </label>
            <label style={styles.label}>
              Bubble gap
              <input
                style={styles.input}
                type="number"
                value={draft.bubblesGap ?? ''}
                onChange={(event) =>
                  setNumber('bubblesGap', event.target.value)
                }
              />
            </label>
            <label style={styles.label}>
              Bubble dimensions (optional)
              <span style={styles.row}>
                {[0, 1].map((index) => (
                  <input
                    key={index}
                    style={styles.input}
                    type="number"
                    aria-label={index === 0 ? 'Bubble width' : 'Bubble height'}
                    value={draft.bubbleDimensions?.[index] ?? ''}
                    onChange={(event) =>
                      setBubbleDimension(
                        index as 0 | 1,
                        event.target.value,
                      )
                    }
                  />
                ))}
              </span>
            </label>
          </>
        ) : (
          <>
            <label style={styles.label}>
              Scan-zone dimensions
              <span style={styles.row}>
                {[0, 1].map((index) => (
                  <input
                    key={index}
                    style={styles.input}
                    type="number"
                    aria-label={index === 0 ? 'Scan width' : 'Scan height'}
                    value={draft.scanZone?.dimensions?.[index] ?? ''}
                    onChange={(event) =>
                      setScanDimension(index as 0 | 1, event.target.value)
                    }
                  />
                ))}
              </span>
            </label>
            <fieldset style={styles.fieldset}>
              <legend>Scan-zone margins</legend>
              <span style={styles.grid}>
                {(['top', 'right', 'bottom', 'left'] as const).map((side) => (
                  <label key={side} style={styles.label}>
                    {side}
                    <input
                      style={styles.input}
                      type="number"
                      value={draft.scanZone?.margins?.[side] ?? ''}
                      onChange={(event) =>
                        setMargin(side, event.target.value)
                      }
                    />
                  </label>
                ))}
              </span>
            </fieldset>
          </>
        )}
        {labelsError && <span style={styles.error}>{labelsError}</span>}
        {missing.length > 0 && (
          <span style={styles.error}>
            Complete before applying: {missing.join(', ')}
          </span>
        )}
        <button
          type="button"
          style={{
            ...styles.button,
            ...(labelsError || missing.length ? styles.disabledButton : {}),
          }}
          disabled={Boolean(labelsError) || missing.length > 0}
          onClick={() => onApplyDraft(draft)}
        >
          Apply block
        </button>
      </div>
    </aside>
  );
}

const styles: Record<string, CSSProperties> = {
  panel: {
    width: 260,
    borderLeft: '1px solid #ddd',
    padding: 12,
    background: '#fafafa',
    overflow: 'auto',
  },
  title: { fontWeight: 600, marginBottom: 8 },
  hint: { color: '#666', fontSize: 13 },
  dl: { fontSize: 13, margin: '0 0 12px' },
  form: { display: 'flex', flexDirection: 'column', gap: 8 },
  label: { display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 },
  input: { padding: 6, fontSize: 13, minWidth: 0, width: '100%' },
  textarea: { padding: 6, fontSize: 13, resize: 'vertical' },
  row: { display: 'flex', gap: 6 },
  grid: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: 6,
  },
  fieldset: {
    border: '1px solid #ddd',
    display: 'flex',
    flexDirection: 'column',
    gap: 6,
    padding: 8,
    margin: 0,
    fontSize: 12,
  },
  error: { color: '#a40000', fontSize: 12 },
  button: {
    padding: '8px 12px',
    backgroundColor: '#0066cc',
    color: 'white',
    border: 'none',
    borderRadius: 4,
    cursor: 'pointer',
  },
  secondaryButton: {
    padding: '6px 10px',
    backgroundColor: '#eee',
    border: '1px solid #ccc',
    borderRadius: 4,
    cursor: 'pointer',
  },
  disabledButton: {
    backgroundColor: '#999',
    cursor: 'not-allowed',
  },
};
