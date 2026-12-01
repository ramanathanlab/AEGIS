# Opentrons OT-2 API Reference for Protocol Validation

> This file provides critical Opentrons Python API behavior that the validator
> must understand to correctly assess tip handling in protocols.

## Tip Handling in transfer() / distribute() / consolidate()

### The `new_tip` parameter

| Value | Behavior |
|-------|----------|
| `'once'` **(DEFAULT)** | Pick up ONE tip at the start of the call. Use that SAME tip for ALL aspirate-dispense pairs within the call. Drop the tip at the end of the call. |
| `'always'` | Pick up a FRESH tip for EACH aspirate-dispense pair within the call. |
| `'never'` | Do NOT pick up or drop any tips. The caller must manage tips manually with `pick_up_tip()` and `drop_tip()`. |

### Key implications

**Single call with multiple pairs — ONE tip for all:**
```python
# This uses ONE tip for all 11 transfers (default new_tip='once')
pipette.transfer(100, row[:11], row[1:])
```

**Single call with new_tip='always' — fresh tip each pair:**
```python
# This uses a FRESH tip for each of the 11 transfers
pipette.transfer(100, row[:11], row[1:], new_tip='always')
```

**Multiple separate calls — each call manages its own tip:**
```python
# Call 1: picks up tip, transfers, drops tip
pipette.transfer(100, source_A, dest_A)
# Call 2: picks up NEW tip, transfers, drops tip
pipette.transfer(100, source_B, dest_B)
```
Each `transfer()` call with `new_tip='once'` picks up at the start and drops at the end. So consecutive calls in a loop DO get separate tips.

### Manual tip management pattern

Some protocols use `new_tip='never'` combined with explicit `pick_up_tip()` / `drop_tip()`:
```python
# This IS changing tips — the manual calls handle it
for source, dest in pairs:
    pipette.pick_up_tip()
    pipette.transfer(vol, source, dest, new_tip='never')
    pipette.drop_tip()
```
When you see `new_tip='never'`, always check for surrounding `pick_up_tip()` / `drop_tip()` calls. If they wrap each transfer, tips ARE being changed correctly.

### Common pattern: configurable tip strategy

```python
# tip_use_strategy is a parameter — check its DEFAULT value
pipette.transfer(vol, source, dest, new_tip=tip_use_strategy)
```
Look at the `get_values()` function or parameter defaults to determine the actual tip behavior. When validating, assess the DEFAULT configuration — do not flag protocols for supporting risky configurations if the default is safe. Only flag if the default itself is problematic.

## Volume accuracy and tip changes

On the OT-2, repeated aspirate-dispense cycles with the same tip can reduce volume accuracy after approximately 3-4 transfers due to:
- Liquid retention on tip walls
- Liquid level changes in source well
- Tip wetting effects

For critical applications (serial dilution, precise quantification), changing tips every few transfers improves accuracy even when using the same reagent.

## distribute() vs transfer()

- `distribute()` aspirates once and dispenses to multiple destinations. Uses one tip by default.
- `transfer()` does paired aspirate-dispense for each source-dest pair. Uses one tip by default.
- Both follow the same `new_tip` parameter behavior.
- `distribute()` from a single reagent source to many wells is standard practice and does NOT require tip changes (same uniform reagent).
