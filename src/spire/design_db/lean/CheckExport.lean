/- The Design DB's checker for a submitted proof (Lean ≥ 4.35). Reads two exports (`leanexport`, in separate
   projects) as data and never loads a file of the submitted project. The statement comparison and the axiom
   walk are the library functions behind `lake comparator`; between them sits the one step the comparator does not
   offer: an axiom of `bv_decide` is admitted only after its certificate has been checked again.

   Prints one line `AXIOMS <name>…` with the axioms the theorem rests on, then `ACCEPT <theorem>: …` (exit 0) or
   `REJECT <theorem>: <reason>` (exit 1).

   Usage: lean --run CheckExport.lean <challenge export> <solution export> <theorem>

   Written by spire.design_db.lean.proof_check; the gate copies it into the work folder. -/
import Lean
import LeanExport.Parse
import Lake.Check.Compare
import Lake.Check.Axioms
open Lean Meta

def stdAxioms : Array Name := #[``propext, ``Quot.sound, ``Classical.choice]

/-- The constants the kernel treats specially; `lake comparator` compares the same list (Lake/CLI/Check.lean). -/
def primitives : Array Name := #[``Nat.add, ``Nat.sub, ``Nat.mul, ``Nat.pow, ``Nat.gcd, ``Nat.div, ``Nat.mod,
  ``Nat.beq, ``Nat.ble, ``Nat.land, ``Nat.lor, ``Nat.xor, ``Nat.shiftLeft, ``Nat.shiftRight, ``String.ofList,
  ``Char.ofNat, ``List, ``eagerReduce, ``Nat, ``String, ``String.mk, ``Char, ``optParam, ``autoParam,
  ``semiOutParam, ``outParam, ``Quot, ``Quot.mk, ``Quot.lift, ``Quot.ind]

def certHead : Name := `Std.Tactic.BVDecide.Reflect.verifyBVExpr

/-- The only functions that certificate data may use besides constructors and inductive types. -/
def dataFns : Array Name := #[``instOfNatNat, ``OfNat.ofNat, ``BitVec.ofNat, `Std.Tactic.BVDecide.BVLogicalExpr]

def usedBy (ci : ConstantInfo) : Array Name := Id.run do
  let mut es : Array Expr := #[ci.type]
  let mut out : Array Name := #[]
  match ci with
  | .defnInfo v => es := es.push v.value
  | .thmInfo v => es := es.push v.value
  | .opaqueInfo v => es := es.push v.value
  | .inductInfo v => out := out ++ v.ctors.toArray
  | _ => pure ()
  for e in es do out := out ++ e.getUsedConstants
  return out

/-- Every axiom that `root` depends on in the export. -/
def axiomsOf (m : Std.HashMap Name ConstantInfo) (root : Name) : Array Name := Id.run do
  let mut seen : NameSet := {}
  let mut axs : Array Name := #[]
  let mut todo : Array Name := #[root]
  while todo.size > 0 do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c then continue
    seen := seen.insert c
    let some ci := m[c]? | continue
    if ci matches .axiomInfo _ then axs := axs.push c
    for d in usedBy ci do unless seen.contains d do todo := todo.push d
  return axs

/-- The project's own constants below `roots`, dependencies first. A constant that the reference export (the
    challenge's, written from trusted files only) also has must be identical to it. Every other one must be a plain
    definition made of literal data, as `bv_decide` writes it. -/
partial def projectDefs (ref m : Std.HashMap Name ConstantInfo) (roots : Array Name) :
    Except String (Array DefinitionVal) := do
  let rec go (c : Name) (st : NameSet × Array DefinitionVal) : Except String (NameSet × Array DefinitionVal) := do
    if st.1.contains c then return st
    let mut st := (st.1.insert c, st.2)
    let some ci := m[c]? | throw s!"{c} is missing in the export"
    if let some ri := ref[c]? then
      unless ri == ci do throw s!"{c} differs from the reference constant of this name"
      for d in usedBy ci do st ← go d st
      return st
    let .defnInfo v := ci | throw s!"{c} is neither a reference constant nor a definition"
    unless v.safety == .safe && v.levelParams.isEmpty do throw s!"{c} is not a plain definition"
    for d in usedBy ci do
      let literal := match ref[d]? with
        | some (.ctorInfo _) | some (.inductInfo _) => true
        | some _ => dataFns.contains d
        | none => false
      unless literal do throw s!"{c} uses {d}, which is not literal data"
      st ← go d st
    return (st.1, st.2.push v)
  let mut st : NameSet × Array DefinitionVal := ({}, #[])
  for r in roots do st ← go r st
  return st.2

unsafe def main (args : List String) : IO UInt32 := do
  let [chPath, solPath, thm] := args | do IO.eprintln "usage: see the head of this file"; return 2
  let thmName := thm.toName
  let reject (msg : String) : IO UInt32 := do IO.println s!"REJECT {thm}: {msg}"; return 1
  let ch ← LeanExport.parseStream <| .ofHandle (← IO.FS.Handle.mk chPath .read)
  let sol ← LeanExport.parseStream <| .ofHandle (← IO.FS.Handle.mk solPath .read)
  -- 1. the statement and everything it refers to are the challenge's (as in `lake comparator`)
  if let .error e := Lake.Check.compareAt ch sol (#[thmName] ++ stdAxioms) #[] primitives then return ← reject e
  -- 2. axioms beyond the standard three must be certificates of `bv_decide`
  let mut std : Array Name := #[]
  let mut certs : Array (Name × Expr) := #[]
  for a in axiomsOf sol.constMap thmName do
    if stdAxioms.contains a then std := std.push a; continue
    let some ci := sol.constMap[a]? | return ← reject s!"axiom {a} not found"
    let ty := ci.type
    if ci.levelParams.isEmpty && ty.isAppOfArity ``Eq 3 && ty.appArg!.isConstOf ``Bool.true
        && ty.appFn!.appFn!.appArg!.isConstOf ``Bool && ty.appFn!.appArg!.isAppOfArity certHead 2 then
      certs := certs.push (a, ty.appFn!.appArg!)
    else return ← reject s!"axiom {a} is not allowed"
  -- 3. each certificate is checked again, with the toolchain's checker and the candidate's terms as data
  initSearchPath (← findSysroot)
  let base ← importModules #[{module := `Std}] {} 0
  let roots := certs.foldl (fun acc (_, e) => acc ++ e.getUsedConstants) #[]
  let defs ← match projectDefs ch.constMap sol.constMap roots with
    | .ok ds => pure ds
    | .error e => return ← reject s!"certificate: {e}"
  let ctx : Core.Context := { fileName := "<proof_check>", fileMap := default, maxRecDepth := 100000, maxHeartbeats := 0 }
  let check : MetaM (Option String) := do
    for v in defs do
      try addAndCompile (.defnDecl v)
      catch ex => return some s!"certificate data {v.name} is not accepted: {← ex.toMessageData.toString}"
    let mut bad := #[]
    for (a, e) in certs do
      let ok ← try evalExpr Bool (mkConst ``Bool) e catch _ => pure false
      unless ok do bad := bad.push a
    if bad.isEmpty then return none
    return some s!"{bad.size} certificate axiom(s) do not check, e.g. {bad[0]!}"
  let (err, _) ← check.toIO ctx { env := base }
  if let some e := err then return ← reject e
  -- 4. no other axiom anywhere below the theorem (the comparator's walk, with the checked certificates permitted)
  if let .error e := Lake.Check.checkAxioms sol #[thmName] #[] (stdAxioms ++ certs.map (·.1)) then return ← reject e
  let names := (std ++ certs.map (·.1)).toList.map toString
  IO.println ("AXIOMS " ++ String.intercalate " " names)
  let note := s!"{std.size} standard axioms and {certs.size} certificates, all checked again"
  IO.println s!"ACCEPT {thm}: statement matches; {note}"
  return 0
