import {
  Button,
  makeStyles,
  Popover,
  PopoverSurface,
  PopoverTrigger,
  ToolbarButton,
  useArrowNavigationGroup,
} from "@fluentui/react-components";
import { MathFormulaRegular } from "@fluentui/react-icons";
import { debounce } from "lodash";
import { ReactNode, useCallback, useMemo, useState } from "react";

export interface SymbolsButtonProps {
  onDismissed?: () => void;
  onSymbolChosen: (symbol: string) => void;
  onSymbolPairChosen: (first: string, second: string) => void;
}

const useStyles = makeStyles({
  symbolButton: {
    fontFamily: "DejaVu Mono",
    minWidth: "unset",
    wordSpacing: "-0.5ch",
  },
});

export const SymbolsButton = (props: SymbolsButtonProps): ReactNode => {
  const { onDismissed } = props;
  const [showCallout, setShowCallout] = useState(false);
  const styles = useStyles();
  const arrowNavigationGroup = useArrowNavigationGroup({
    axis: "grid-linear",
    circular: true,
  });

  const setShowCalloutDebounced = useMemo(
    () =>
      debounce((show: boolean) => {
        setShowCallout(show);
        if (!show) {
          onDismissed?.();
        }
      }, 200),
    [onDismissed],
  );

  const dismiss = useCallback(() => {
    setShowCalloutDebounced.cancel();
    setShowCallout(false);
    onDismissed?.();
  }, [onDismissed, setShowCalloutDebounced]);

  const dismissDebounced = useCallback(() => {
    setShowCalloutDebounced(false);
  }, [setShowCalloutDebounced]);

  const openDebounced = useCallback(() => {
    setShowCalloutDebounced(true);
  }, [setShowCalloutDebounced]);

  return (
    <Popover
      onOpenChange={(_, { open }) => setShowCallout(open)}
      open={showCallout}
      positioning={"below-end"}
      trapFocus={true}
    >
      <PopoverTrigger disableButtonEnhancement>
        <ToolbarButton
          icon={<MathFormulaRegular />}
          onMouseEnter={openDebounced}
          onMouseLeave={dismissDebounced}
          title="Symbols"
        />
      </PopoverTrigger>
      <PopoverSurface
        onMouseEnter={openDebounced}
        onMouseLeave={dismissDebounced}
        style={{
          padding: "4px",
        }}
      >
        <div
          {...arrowNavigationGroup}
          style={{
            display: "grid",
            gridAutoRows: "32px",
            gridTemplateColumns: "repeat(3, 1fr)",
          }}
        >
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolChosen("π");
              dismiss();
            }}
            title="pi"
          >
            π
          </Button>
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolChosen("θ");
              dismiss();
            }}
            title="theta"
          >
            θ
          </Button>
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolChosen("⁻¹");
              dismiss();
            }}
            title="Inverse function"
          >
            ⁻¹
          </Button>
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolPairChosen("|", "|");
              dismiss();
            }}
            title="Absolute value"
          >
            | |
          </Button>
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolPairChosen("⌊", "⌋");
              dismiss();
            }}
            title="Floor"
          >
            ⌊ ⌋
          </Button>
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolPairChosen("⌈", "⌉");
              dismiss();
            }}
            title="Ceiling"
          >
            ⌈ ⌉
          </Button>
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolChosen("∧");
              dismiss();
            }}
            title="Logical AND"
          >
            ∧
          </Button>
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolChosen("∨");
              dismiss();
            }}
            title="Logical OR"
          >
            ∨
          </Button>
          <Button
            appearance="subtle"
            className={styles.symbolButton}
            onClick={() => {
              props.onSymbolChosen("¬");
              dismiss();
            }}
            title="Logical NOT"
          >
            ¬
          </Button>
        </div>
      </PopoverSurface>
    </Popover>
  );
};
