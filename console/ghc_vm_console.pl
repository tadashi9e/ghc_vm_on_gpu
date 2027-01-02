% -*- mode:prolog -*-
:- module(ghc_vm_console, [
    compile_gir_file/4,
    gir_run/4
]).

:- use_module(library(lists)).
:- use_module(library(socket)).
:- use_module(library(http/json)).

% ---------------------------------------------------------------------
% Micro Op-Code
% ---------------------------------------------------------------------
opcode(enter,      1).  % a0=num_vars, a1=arity
opcode(spawn,      2).  % a0=target_pc, a1=arity, out=tpl_base
opcode(jump,       3).  % a0=target_pc, a1=arity, out=tpl_base
opcode(suspend,    4).  % a0=retry_pc
opcode(match_int,  5).  % a0=reg, a1=imm_int
opcode(match_nil,  6).  % a0=reg
opcode(match_list, 7).  % a0=reg, a1=head_reg (-1=void), out=tail_reg (-1=void)
opcode(cmp,        8).  % a0=reg0, a1=reg1, out=cmp_type (0:<, 1:<=, 2:>, 3:>=, 4:==)
opcode(put_int,    9).  % a0=imm_int, out=dst_reg
opcode(put_nil,   10).  % out=dst_reg
opcode(make_list, 11).  % a0=head_reg, a1=tail_reg, out=dst_reg
opcode(unify,     12).  % a0=reg0, a1=reg1
opcode(add,       13).  % a0=reg0, a1=reg1, out=dst_reg
opcode(sub,       14).  % a0=reg0, a1=reg1, out=dst_reg
opcode(mul,       15).  % a0=reg0, a1=reg1, out=dst_reg
opcode(div,          17).
opcode(mod,          18).
opcode(match_struct, 19).
opcode(get_arg,      20).
opcode(make_struct,  21).
opcode(set_arg,      22).
opcode(cmp_i,        23).
opcode(add_i,        24).
opcode(sub_i,        25).
opcode(mul_i,        26).
opcode(div_i,        27).
opcode(mod_i,        28).

% Special PC constants
pc_done(-1).
pc_fail(-2).

% Term tags & Symbol IDs
tag_var(0).
tag_int(1).
tag_struct(2).

fid_nil(10).
fid_cons(11).
func_id([],    10) :- !.
func_id('[|]', 11) :- !.
func_id(Name,  ID) :- atom_codes(Name, [C|_]), ID is 100 + C.

% ---------------------------------------------------------------------
% .gir File Loader
% ---------------------------------------------------------------------
read_gir_terms(File, Terms) :-
    open(File, read, In),
    read_all_terms(In, Terms),
    close(In).

read_all_terms(In, Terms) :-
    read_term(In, T, []),
    (   T == end_of_file
    ->  Terms = []
    ;   Terms = [T | Rest],
        read_all_terms(In, Rest)
    ).

group_gir_predicates([], []).
group_gir_predicates([label(L), goal(Name/Arity) | Rest], [pred(Name/Arity, Clauses) | Preds]) :- !,
    collect_pred_clauses([label(L) | Rest], Clauses, RemTerms),
    group_gir_predicates(RemTerms, Preds).
group_gir_predicates([_ | Rest], Preds) :-
    group_gir_predicates(Rest, Preds).

collect_pred_clauses([], [], []).
collect_pred_clauses([label(L1), goal(G) | Rest], [], [label(L1), goal(G) | Rest]) :- !.
collect_pred_clauses([label(L) | Rest], [clause(L, Body) | Clauses], Rem) :- !,
    take_until_next_label(Rest, Body, AfterClause),
    collect_pred_clauses(AfterClause, Clauses, Rem).
collect_pred_clauses([_ | Rest], Clauses, Rem) :-
    collect_pred_clauses(Rest, Clauses, Rem).

take_until_next_label([], [], []).
take_until_next_label([label(L) | Rest], [], [label(L) | Rest]) :- !.
take_until_next_label([T | Rest], [T | Body], Rem) :-
    take_until_next_label(Rest, Body, Rem).

% ---------------------------------------------------------------------
% Static Heap, Operation Table, Template Pool
% ---------------------------------------------------------------------
init_static_heap(heap(1,
                      [2],  % TAG_STRUCT(2)
                      [10], % FID_NIL(10)
                      [0],  % arity: 0
                      [-1], % arg0: -1
                      [-1]  % arg1: -1
                     )) :- !.

alloc_heap_node(Tag, Val, Arity, A0, A1,
                heap(N, Ts, Vs, As, X0, X1),
                heap(N1, Ts1, Vs1, As1, X0_1, X1_1), N) :-
    N1 is N + 1,
    append(Ts, [Tag], Ts1), append(Vs, [Val], Vs1), append(As, [Arity], As1),
    append(X0, [A0], X0_1), append(X1, [A1], X1_1).

init_inst_table(insts(2,
                      [inst(put_nil, empty, empty, empty, done, fail),
                       inst(unify, reg(0), reg(1), empty, done, fail)],
                      [])).

current_pc(insts(PC, _, _), PC).

emit_micro(Op, A0, A1, Out, OkPC, FailPC,
           insts(PC, Insts, Pool),
           insts(PC1, Insts1, Pool), PC) :-
    PC1 is PC + 1,
    append(Insts, [inst(Op, A0, A1, Out, OkPC, FailPC)], Insts1).

emit_tpl_pool(Specs,
              insts(PC, Insts, Pool),
              insts(PC, Insts, Pool1), Base) :-
    length(Pool, Base),
    append(Pool, Specs, Pool1).

dump_insts(insts(_, Insts, Pool), EntryMap) :-
    dump_insts_aux(Insts, Pool, EntryMap, 0).
dump_insts_aux([], _, _, _) :- !.
dump_insts_aux([inst(Op, A0, A1, Out, Ok, Fail)|Insts], Pool, EntryMap, PC) :- !,
    ( member(PredKey-PC, EntryMap) ; PredKey = ' '),
    format('~t~d~3| ~w~15|: ~18|~w ~30|~w~45|~w~60|~w~70| | ~w~78| ~w~n',
           [PC, PredKey, Op, A0, A1, Out, Ok, Fail]),
    ( A1 = arity(Arity), Out = tpl(Index) -> dump_tpl_aux(Index, Arity, Pool)
    ; true ),
    PC1 is PC + 1,
    dump_insts_aux(Insts, Pool, EntryMap, PC1).

dump_tpl_aux(Index, Arity, Pool) :-
    ( Index == 0 -> dump_tpl_aux2(Arity, Pool, 0)
    ; Pool = [_ | Pool2], Index1 is Index - 1, dump_tpl_aux(Index1, Arity, Pool2) ).
dump_tpl_aux2(0, _, _) :- !, nl.
dump_tpl_aux2(Count, [Spec|Pool], Reg) :-
    format('  reg(~w) => out(~w)', [Spec, Reg]),
    Count1 is Count - 1,
    Reg1 is Reg + 1,
    dump_tpl_aux2(Count1, Pool, Reg1).

query_insts_ops([], []) :- !.
query_insts_ops([inst(OpName, _, _, _, _, _)|Insts], [OpCode|Ops]) :-
    opcode(OpName, OpCode),
    query_insts_ops(Insts, Ops).
query_insts_a0s([], []) :- !.
query_insts_a0s([inst(_,A0,_,_,_,_)|Insts], [A0Val|A0s]) :-
    ( A0 = empty -> A0Val = 0
    ; A0 =.. [_, A0Val] ),
    query_insts_a0s(Insts, A0s).
query_insts_a1s([], []) :- !.
query_insts_a1s([inst(_,_,A1,_,_,_)|Insts], [A1Val|A1s]) :-
    ( A1 = empty -> A1Val = 0
    ; A1 =.. [_, A1Val] ),
    query_insts_a1s(Insts, A1s).

query_insts_outs([], []) :- !.
query_insts_outs([inst(_,_,_,Out,_,_)|Insts], [OutCode|Outs]) :-
    ( Out = empty -> OutCode = 0
    ; Out = type(T) -> cmp_code(T, OutCode)
    ; Out =.. [_, OutCode] ),
    query_insts_outs(Insts, Outs).

query_insts_oks([], []) :- !.
query_insts_oks([inst(_,_,_,_,Ok,_)|Insts], [OkPC|OkPCs]) :-
    ( Ok == done -> pc_done(OkPC)
    ; Ok == fail -> pc_fail(OkPC)
    ; Ok = pc(OkPC) ),
    query_insts_oks(Insts, OkPCs).

query_insts_fails([], []) :- !.
query_insts_fails([inst(_,_,_,_,_,Fail)|Insts], [FailPC|FailPCs]) :-
    ( Fail == done -> pc_done(FailPC)
    ; Fail == fail -> pc_fail(FailPC)
    ; Fail = pc(FailPC) ),
    query_insts_fails(Insts, FailPCs).

% ---------------------------------------------------------------------
% Register Bindings (in / Y / X Registers to SSA Slots)
% ---------------------------------------------------------------------
lookup_reg(reg(in, K), RMap, Slot) :- !,
    (member(in(K)-Slot, RMap) -> true ; Slot is K - 1).
lookup_reg(reg(Kind, K), RMap, Slot) :-
    Key =.. [Kind, K],
    (member(Key-Slot, RMap) -> true ; Slot is K - 1).

bind_reg(reg(Kind, K), NewSlot, RMap, [Key-NewSlot | Clean]) :-
    Key =.. [Kind, K],
    exclude(same_key(Key), RMap, Clean).

same_key(K, K-_).

init_in_regs(I, Arity, []) :- I > Arity, !.
init_in_regs(I, Arity, [in(I)-Slot | Rest]) :-
    Slot is I - 1,
    I1 is I + 1,
    init_in_regs(I1, Arity, Rest).

% ---------------------------------------------------------------------
% Compiler
% ---------------------------------------------------------------------
compile_gir_file(GirFile, Query, StepsPerFrame, Payload) :-
    read_gir_terms(GirFile, Terms),
    group_gir_predicates(Terms, RawPreds),
    functor(Query, QName, QArity),
    filter_reachable_preds([QName/QArity], RawPreds, [], Preds),
    init_static_heap(H0),
    init_inst_table(I0),
    build_pred_entry_map(Preds, EntryMap),
    compile_all_preds(Preds, EntryMap, H0, H1, I0, I1),
    compile_query(Query, EntryMap, H1, HFinal, I1, IFinal, QueryDict),
    HFinal = heap(_, Ts, Vs, As, X0, X1),
    HeapDict = _{tag: Ts, val: Vs, arity: As, arg0: X0, arg1: X1},
    IFinal = insts(_, Insts, Pool),
    dump_insts(IFinal, EntryMap),
    query_insts_ops(Insts, Ops),
    query_insts_a0s(Insts, A0s),
    query_insts_a1s(Insts, A1s),
    query_insts_outs(Insts, Outs),
    query_insts_oks(Insts, Oks),
    query_insts_fails(Insts, Fails),
    InstDict = _{
        inst_op: Ops, inst_a0: A0s, inst_a1: A1s,
        inst_out: Outs, inst_ok: Oks, inst_fail: Fails,
        arg_tpl_pool: Pool
    },
    merge_dicts([HeapDict, InstDict, QueryDict, _{steps_per_frame: StepsPerFrame}], Payload),
    format('Payload=~w~n', [Payload]).

filter_reachable_preds([], _, _, []).
filter_reachable_preds([PredKey | Queue], AllPreds, Visited, Result) :-
    (   member(PredKey, Visited)
    ->  filter_reachable_preds(Queue, AllPreds, Visited, Result)
    ;   member(pred(PredKey, Clauses), AllPreds)
    ->  collect_callees_in_clauses(Clauses, Callees),
        append(Queue, Callees, NextQueue),
        Result = [pred(PredKey, Clauses) | RestResult],
        filter_reachable_preds(NextQueue, AllPreds, [PredKey | Visited], RestResult)
    ;   filter_reachable_preds(Queue, AllPreds, [PredKey | Visited], Result)
    ).

collect_callees_in_clauses([], []).
collect_callees_in_clauses([clause(_, Insts) | Cs], Callees) :-
    findall(Target, (
        member(Inst, Insts),
        (Inst = spawn(Target) ; Inst = execute(Target))
    ), C1),
    collect_callees_in_clauses(Cs, C2),
    append(C1, C2, Callees).

build_pred_entry_map([], []).
build_pred_entry_map([pred(PredKey, _) | Rest], [PredKey-_EntryPC | MapRest]) :-
    build_pred_entry_map(Rest, MapRest).

compile_all_preds([], _, H, H, I, I).
compile_all_preds([pred(PredKey, Clauses) | Rest], EntryMap, H0, H2, I0, I2) :-
    PredKey = _/Arity,
    member(PredKey-EntryPC, EntryMap),
    current_pc(I0, EntryPC),
    compile_pred_clauses(Clauses, Arity, EntryPC, EntryMap, H0, H1, I0, I1),
    compile_all_preds(Rest, EntryMap, H1, H2, I1, I2).

compile_pred_clauses([], _, RetryPC, _, H, H, I0, I1) :-
    emit_micro(suspend, pc(RetryPC), empty, empty, done, fail, I0, I1, _).

compile_pred_clauses([Clause | Rest], Arity, RetryPC, EntryMap, H0, H2, I0, I2) :-
    current_pc(I0, CurClausePC),
    compile_one_clause(Clause, Arity, FailTargetPC, EntryMap, H0, H1, I0, Ia),
    (   Rest = [clause(_, [otherwise | _]) | _]
    ->  current_pc(Ia, FailTargetPC),
        emit_micro(suspend, pc(CurClausePC), empty, empty, pc(NextClausePC), fail, Ia, I1, _),
        current_pc(I1, NextClausePC)
    ;   I1 = Ia,
        current_pc(I1, FailTargetPC)
    ),
    compile_pred_clauses(Rest, Arity, RetryPC, EntryMap, H1, H2, I1, I2).

compile_one_clause(clause(_, Insts), Arity, NextClausePC, EntryMap, H0, H2, I0, I2) :-
    split_at_activate(Insts, GuardInsts, BodyInsts),
    init_in_regs(1, Arity, RMap0),
    StartSlot = Arity,
    emit_micro(enter, nvars(NumVars), arity(Arity), empty, pc(FirstGuardPC), fail,
               I0, Ia, _),
    current_pc(Ia, FirstGuardPC),
    compile_guard_chain(GuardInsts, NextClausePC, RMap0, RMap1, StartSlot, Slot1, H0, H1, Ia, Ib),
    compile_body_chain(BodyInsts, EntryMap, RMap1, _, Slot1, NumVars, H1, H2, Ib, I2).

split_at_activate([], [], []).
split_at_activate([activate | Rest], [], Rest) :- !.
split_at_activate([X | Rest], [X | Gs], Bs) :-
    split_at_activate(Rest, Gs, Bs).

% ---------------------------------------------------------------------
% Guard Operations
% ---------------------------------------------------------------------
compile_guard_chain([], _, RMap, RMap, Slot, Slot, H, H, I, I) :- !.

compile_guard_chain([Inst | Rest], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    functor(Inst, F, _),
    member(F, [goal, requires, try_guard_else, try_guard_else_suspend, otherwise]), !,
    compile_guard_chain(Rest, FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2).

compile_guard_chain([wait(Reg) | Rest], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(Reg, RMap0, V0),
    emit_micro(cmp, reg(V0), reg(V0), type('=='), pc(NextPC), pc(FailPC), I0, I1, _),
    current_pc(I1, NextPC),
    compile_guard_chain(Rest, FailPC, RMap0, RMap2, S0, S2, H0, H2, I1, I2).

% check_nil(Reg) -> OP_MATCH_NIL
compile_guard_chain([check_nil(Reg) | Rest], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(Reg, RMap0, V0),
    emit_micro(match_nil, reg(V0), empty, empty, pc(NextPC), pc(FailPC), I0, I1, _),
    current_pc(I1, NextPC),
    compile_guard_chain(Rest, FailPC, RMap0, RMap2, S0, S2, H0, H2, I1, I2).

compile_guard_chain([seq(1,_),
                     Out,
                     call(integer/1) | Rest], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    !,
    guard_out_to_slot(Out, RMap0, RMapA, S0, S1, I0, Ia, Slot),
    emit_micro(match_int, reg(Slot), empty, empty, pc(NextPC), pc(FailPC), Ia, I1, _),
    current_pc(I1, NextPC),
    compile_guard_chain(Rest, FailPC, RMapA, RMap2, S1, S2, H0, H2, I1, I2).

compile_guard_chain([check_constant(C, Reg) | Rest], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    integer(C), !,
    lookup_reg(Reg, RMap0, V0),
    emit_micro(cmp_i, reg(V0), integer(C), type('=='), pc(NextPC), pc(FailPC), I0, I1, _),
    current_pc(I1, NextPC),
    compile_guard_chain(Rest, FailPC, RMap0, RMap2, S0, S2, H0, H2, I1, I2).

compile_guard_chain([check_structure(F/Arity, Reg) | Rest0], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(Reg, RMap0, StructSlot),
    func_id(F, FID),
    emit_micro(match_struct, reg(StructSlot), fid(FID), arity(Arity),
               pc(NextPC), pc(FailPC), I0, Ia, _),
    current_pc(Ia, NextPC),
    parse_read_struct_args(0, Arity, StructSlot, Rest0, Rest1, FailPC, RMap0, RMap1, S0, S1, H0, H1, Ia, Ib),
    compile_guard_chain(Rest1, FailPC, RMap1, RMap2, S1, S2, H1, H2, Ib, I2).

compile_guard_chain([check_list(Reg) | Rest0], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(Reg, RMap0, ListSlot),
    parse_read_list_chain(ListSlot, Rest0, Rest1, FailPC, RMap0, RMap1, S0, S1, H0, H1, I0, I1),
    compile_guard_chain(Rest1, FailPC, RMap1, RMap2, S1, S2, H1, H2, I1, I2).

compile_guard_chain([seq(3, _), Out1, Out2, out_variable(ResReg, _), call(Arith/3) | Rest],
                    FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    member(Arith-OpName, ['__add__'-add, '__sub__'-sub, '__mul__'-mul, '__div__'-div, '__mod__'-mod]), !,
    guard_out_to_slot(Out1, RMap0, RMapA, S0, SA, I0, Ia, Slot0),
    guard_out_to_slot(Out2, RMapA, RMapB, SA, SB, Ia, Ib, Slot1),
    OutSlot = SB, SC is SB + 1,
    bind_reg(ResReg, OutSlot, RMapB, RMap1),
    emit_micro(OpName, reg(Slot0), reg(Slot1), reg(OutSlot),
               pc(NextPC), pc(FailPC), Ib, I1, _),
    current_pc(I1, NextPC),
    compile_guard_chain(Rest, FailPC, RMap1, RMap2, SC, S2, H0, H2, I1, I2).

compile_guard_chain([seq(2, _), out_variable(DstReg, _), out_value(SrcReg, _), call((:=)/2) | Rest],
                    FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(SrcReg, RMap0, SrcSlot),
    bind_reg(DstReg, SrcSlot, RMap0, RMap1),
    compile_guard_chain(Rest, FailPC, RMap1, RMap2, S0, S2, H0, H2, I0, I2).

compile_guard_chain([seq(2, _), Out1, Out2, call(Cmp/2) | Rest], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    guard_out_to_slot(Out1, RMap0, RMapA, S0, SA, I0, Ia, Slot0),
    ( Out2 = out_constant(N, reg(out, 2)), integer(N)
    ->
    RMapA = RMap1, SA = S1, Ia = Ib,
    emit_micro(cmp_i, reg(Slot0), integer(N), type(Cmp),
               pc(NextPC), pc(FailPC), Ib, I1, _)
    ; guard_out_to_slot(Out2, RMapA, RMap1, SA, S1, Ia, Ib, Slot1),
      emit_micro(cmp, reg(Slot0), reg(Slot1), type(Cmp),
                 pc(NextPC), pc(FailPC), Ib, I1, _) ),
    current_pc(I1, NextPC),
    compile_guard_chain(Rest, FailPC, RMap1, RMap2, S1, S2, H0, H2, I1, I2).

parse_read_struct_args(Idx, Arity, _, Stream, Stream, _, RMap, RMap, S, S, H, H, I, I) :-
    Idx >= Arity, !.
parse_read_struct_args(Idx, Arity, StructSlot, Stream0, Stream2, FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    extract_read_child(Stream0, Stream1, ChildSlot, ChildFollowups, RMap0, RMapA, S0, SA),
    emit_micro(get_arg, reg(StructSlot), index(Idx), reg(ChildSlot),
               pc(NextPC), pc(FailPC), I0, Ia, _),
    current_pc(Ia, NextPC),
    run_read_followups(ChildFollowups, FailPC, RMapA, RMapB, SA, SB, H0, HA, Ia, Ib),
    Idx1 is Idx + 1,
    parse_read_struct_args(Idx1, Arity, StructSlot, Stream1, Stream2, FailPC, RMapB, RMap2, SB, S2, HA, H2, Ib, I2).

parse_read_list_chain(ListSlot, Stream0, Stream2, FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    extract_read_child(Stream0, Stream1, HeadSlot, HeadFollowups, RMap0, RMapA, S0, SA),
    extract_read_child(Stream1, Stream2, TailSlot, TailFollowups, RMapA, RMapB, SA, SB),
    emit_micro(match_list, reg(ListSlot), reg(HeadSlot), reg(TailSlot),
               pc(NextPC), pc(FailPC), I0, Ia, _),
    current_pc(Ia, NextPC),
    run_read_followups(HeadFollowups, FailPC, RMapB, RMapC, SB, SC, H0, H1, Ia, Ib),
    run_read_followups(TailFollowups, FailPC, RMapC, RMap2, SC, S2, H1, H2, Ib, I2).
extract_read_child([read_void | Rest], Rest, -1, [], RMap, RMap, S, S) :- !.
extract_read_child([read_variable(Reg) | Rest], Rest, NewSlot, [], RMap0, RMap1, S0, S1) :- !,
    NewSlot = S0,
    S1 is S0 + 1,
    bind_reg(Reg, NewSlot, RMap0, RMap1).
extract_read_child([read_value(Reg) | Rest], Rest, NewSlot, [eq(NewSlot, OldSlot)], RMap, RMap, S0, S1) :- !,
    lookup_reg(Reg, RMap, OldSlot),
    NewSlot = S0,
    S1 is S0 + 1.
extract_read_child([read_constant(C) | Rest], Rest, NewSlot, [const(NewSlot, C)], RMap, RMap, S0, S1) :- !,
    NewSlot = S0,
    S1 is S0 + 1.
extract_read_child([read_nil | Rest], Rest, NewSlot, [nil(NewSlot)], RMap, RMap, S0, S1) :- !,
    NewSlot = S0,
    S1 is S0 + 1.
extract_read_child([read_list | Rest0], Rest1, NewSlot, [list(NewSlot, SubOps)], RMap0, RMap1, S0, S2) :- !,
    NewSlot = S0,
    S1 is S0 + 1,
    consume_read_subtree(Rest0, Rest1, SubOps, RMap0, RMap1, S1, S2).
consume_read_subtree(Stream0, Stream2, [HKind, TKind], RMap0, RMap2, S0, S2) :-
    extract_read_child(Stream0, Stream1, HSlot, HFollow, RMap0, RMap1, S0, S1),
    extract_read_child(Stream1, Stream2, TSlot, TFollow, RMap1, RMap2, S1, S2),
    HKind = child(HSlot, HFollow),
    TKind = child(TSlot, TFollow).
run_read_followups([], _, RMap, RMap, S, S, H, H, I, I).
run_read_followups([nil(Slot) | Fs], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    emit_micro(match_nil, reg(Slot), empty, empty,
               pc(NextPC), pc(FailPC), I0, I1, _),
    current_pc(I1, NextPC),
    run_read_followups(Fs, FailPC, RMap0, RMap2, S0, S2, H0, H2, I1, I2).
run_read_followups([const(Slot, C) | Fs], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    emit_micro(cmp_i, reg(Slot), integer(C), type('=='),
               pc(NextPC), pc(FailPC), I0, I1, _),
    current_pc(I1, NextPC),
    run_read_followups(Fs, FailPC, RMap0, RMap2, S0, S2, H0, H2, I1, I2).
run_read_followups([eq(S_a, S_b) | Fs], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    emit_micro(cmp, reg(S_a), reg(S_b), type('=='),
               pc(NextPC), pc(FailPC), I0, I1, _), % 4: ==
    current_pc(I1, NextPC),
    run_read_followups(Fs, FailPC, RMap0, RMap2, S0, S2, H0, H2, I1, I2).
run_read_followups([list(Slot, [child(HS, HF), child(TS, TF)]) | Fs], FailPC, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    emit_micro(match_list, reg(Slot), reg(HS), reg(TS),
               pc(NextPC), pc(FailPC), I0, Ia, _),
    current_pc(Ia, NextPC),
    run_read_followups(HF, FailPC, RMap0, RMap1, S0, S1, H0, H1, Ia, Ib),
    run_read_followups(TF, FailPC, RMap1, RMapA, S1, SA, H1, HA, Ib, Ic),
    run_read_followups(Fs, FailPC, RMapA, RMap2, SA, S2, HA, H2, Ic, I2).
guard_out_to_slot(out_value(Reg, _), RMap, RMap, S, S, I, I, Slot) :- !,
    lookup_reg(Reg, RMap, Slot).
guard_out_to_slot(out_constant(C, _), RMap, RMap, S0, S1, I0, I1, Slot) :-
    integer(C),
    Slot = S0, S1 is S0 + 1,
    emit_micro(put_int, integer(C), empty, reg(Slot),
               pc(NextPC), fail, I0, I1, _),
    current_pc(I1, NextPC).
cmp_code('<',   0).
cmp_code('=<',  1).
cmp_code('>',   2).
cmp_code('>=',  3).
cmp_code('=:=', 4).
cmp_code('==',  4).
cmp_code('=\\=', 5).
cmp_code('!=',   5).

% ---------------------------------------------------------------------
% Body Operations
% ---------------------------------------------------------------------
compile_body_chain([], _, RMap, RMap, Slot, Slot, H, H, I, I) :- !.
compile_body_chain([proceed | _], _, RMap, RMap, Slot, Slot, H, H, I, I) :- !.
% get_value(Src, Dst) -> OP_UNIFY
compile_body_chain([get_value(Src, Dst) | Rest], EntryMap, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(Src, RMap0, V0),
    lookup_reg(Dst, RMap0, V1),
    body_next_pc(Rest, I0, NextPC),
    emit_micro(unify, reg(V0), reg(V1), empty, NextPC, fail, I0, I1, _),
    compile_body_chain(Rest, EntryMap, RMap0, RMap2, S0, S2, H0, H2, I1, I2).
% get_nil(Dst) -> OP_PUT_NIL(Tmp) + OP_UNIFY(Dst, Tmp)
compile_body_chain([get_nil(Dst) | Rest], EntryMap, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(Dst, RMap0, V0),
    Tmp = S0, S1 is S0 + 1,
    emit_micro(put_nil, empty, empty, reg(Tmp), pc(PC2), fail, I0, Ia, _),
    current_pc(Ia, PC2),
    body_next_pc(Rest, Ia, NextPC),
    emit_micro(unify, reg(V0), reg(Tmp), empty, NextPC, fail, Ia, I1, _),
    compile_body_chain(Rest, EntryMap, RMap0, RMap2, S1, S2, H0, H2, I1, I2).
% get_constant(C, Dst) -> OP_PUT_INT(C, Tmp) + OP_UNIFY(Dst, Tmp)
compile_body_chain([get_constant(C, Dst) | Rest], EntryMap, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :-
    integer(C), !,
    lookup_reg(Dst, RMap0, V0),
    Tmp = S0, S1 is S0 + 1,
    emit_micro(put_int, integer(C), empty, reg(Tmp), pc(PC2), fail, I0, Ia, _),
    current_pc(Ia, PC2),
    body_next_pc(Rest, Ia, NextPC),
    emit_micro(unify, reg(V0), reg(Tmp), empty, NextPC, fail, Ia, I1, _),
    compile_body_chain(Rest, EntryMap, RMap0, RMap2, S1, S2, H0, H2, I1, I2).
% get_structure(F/Arity, Dst) + unify_* operations
compile_body_chain([get_structure(F/Arity, Dst) | Rest0], EntryMap, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(Dst, RMap0, V0),
    build_struct_micro(F, Arity, Rest0, Rest1, StructSlot, RMap0, RMap1, S0, S1, I0, Ia),
    body_next_pc(Rest1, Ia, NextPC),
    emit_micro(unify, reg(V0), reg(StructSlot), empty, NextPC, fail, Ia, I1, _),
    compile_body_chain(Rest1, EntryMap, RMap1, RMap2, S1, S2, H0, H2, I1, I2).
% get_list(Dst) + unify_* stream
compile_body_chain([get_list(Dst) | Rest0], EntryMap, RMap0, RMap2, S0, S2, H0, H2, I0, I2) :- !,
    lookup_reg(Dst, RMap0, V0),
    parse_build_list(Rest0, Rest1, ListSlot, RMap0, RMap1, S0, S1, I0, Ia),
    body_next_pc(Rest1, Ia, NextPC),
    emit_micro(unify, reg(V0), reg(ListSlot), empty, NextPC, fail, Ia, I1, _),
    compile_body_chain(Rest1, EntryMap, RMap1, RMap2, S1, S2, H0, H2, I1, I2).
% par(Arity, _) / tail(Arity, _) + arguments + spawn / execute
compile_body_chain([CallHdr | Rest0], EntryMap, RMap0, RMap2, S0, S3, H0, H2, I0, I2) :-
    (CallHdr = par(Arity, _) -> Kind = par ; CallHdr = tail(Arity, _) -> Kind = tail), !,
    collect_call_stream(Rest0, ArgSlots, TargetPred, Kind2, Rest1, RMap0, RMap1, S0, S1, I0, Ia),
    emit_call_micro(Kind, Kind2, TargetPred, Arity, ArgSlots, EntryMap, Rest1, S1, S2, Ia, I1),
    compile_body_chain(Rest1, EntryMap, RMap1, RMap2, S2, S3, H0, H2, I1, I2).

parse_build_term([unify_value(Reg) | Rest], Rest, Slot, RMap, RMap, S, S, I, I) :- !,
    lookup_reg(Reg, RMap, Slot).
parse_build_term([write_value(Reg) | Rest], Rest, Slot, RMap, RMap, S, S, I, I) :- !,
    lookup_reg(Reg, RMap, Slot).
parse_build_term([unify_variable(Reg) | Rest], Rest, NewSlot, RMap0, RMap1, S0, S1, I, I) :- !,
    NewSlot = S0, S1 is S0 + 1,
    bind_reg(Reg, NewSlot, RMap0, RMap1).
parse_build_term([write_variable(Reg) | Rest], Rest, NewSlot, RMap0, RMap1, S0, S1, I, I) :- !,
    NewSlot = S0, S1 is S0 + 1,
    bind_reg(Reg, NewSlot, RMap0, RMap1).
parse_build_term([unify_void | Rest], Rest, NewSlot, RMap, RMap, S0, S1, I, I) :- !,
    NewSlot = S0, S1 is S0 + 1.
parse_build_term([write_void | Rest], Rest, NewSlot, RMap, RMap, S0, S1, I, I) :- !,
    NewSlot = S0, S1 is S0 + 1.
parse_build_term([OpNil | Rest], Rest, NewSlot, RMap, RMap, S0, S1, I0, I1) :-
    (OpNil = unify_nil ; OpNil = write_nil), !,
    NewSlot = S0, S1 is S0 + 1,
    emit_micro(put_nil, empty, empty, reg(NewSlot), pc(NextPC), fail, I0, I1, _),
    current_pc(I1, NextPC).
parse_build_term([OpConst | Rest], Rest, NewSlot, RMap, RMap, S0, S1, I0, I1) :-
    (OpConst = unify_constant(C) ; OpConst = write_constant(C)),
    integer(C), !,
    NewSlot = S0, S1 is S0 + 1,
    emit_micro(put_int, integer(C), empty, reg(NewSlot), pc(NextPC), fail, I0, I1, _),
    current_pc(I1, NextPC).
parse_build_term([OpConst | Rest], Rest, NewSlot, RMap, RMap, S0, S1, I0, I1) :-
    (OpConst = unify_constant(C) ; OpConst = write_constant(C)),
    atom(C), !,
    func_id(C, FID),
    NewSlot = S0, S1 is S0 + 1,
    emit_micro(put_int, fid(FID), empty, reg(NewSlot), pc(NextPC), fail, I0, I1, _),
    current_pc(I1, NextPC).
parse_build_term([OpStruct | Rest0], Rest1, StructSlot, RMap0, RMap1, S0, S1, I0, I1) :-
    (OpStruct = unify_structure(F/Arity) ; OpStruct = write_structure(F/Arity)), !,
    build_struct_micro(F, Arity, Rest0, Rest1, StructSlot, RMap0, RMap1, S0, S1, I0, I1).
parse_build_term([OpList | Rest0], Rest1, ListSlot, RMap0, RMap1, S0, S1, I0, I1) :-
    (OpList = unify_list ; OpList = write_list), !,
    parse_build_list(Rest0, Rest1, ListSlot, RMap0, RMap1, S0, S1, I0, I1).

parse_build_n_terms(0, Rest, Rest, RMap, RMap, S, S, I, I) :- !.
parse_build_n_terms(N, Rest0, Rest2, RMap0, RMap2, S0, S2, I0, I2) :-
    N > 0,
    parse_build_term(Rest0, Rest1, _, RMap0, RMap1, S0, S1, I0, I1),
    N1 is N - 1,
    parse_build_n_terms(N1, Rest1, Rest2, RMap1, RMap2, S1, S2, I1, I2).

parse_build_list(Stream0, Stream2, ListSlot, RMap0, RMap2, S0, S3, I0, I2) :-
    parse_build_term(Stream0, Stream1, HSlot, RMap0, RMap1, S0, S1, I0, Ia),
    parse_build_term(Stream1, Stream2, TSlot, RMap1, RMap2, S1, S2, Ia, Ib),
    ListSlot = S2, S3 is S2 + 1,
    emit_micro(make_list, reg(HSlot), reg(TSlot), reg(ListSlot),
               pc(NextPC), fail, Ib, I2, _),
    current_pc(I2, NextPC).

build_struct_micro(F, Arity, Stream0, Stream1, StructSlot, RMap0, RMap1, S0, S2, I0, I2) :-
    func_id(F, FID),
    StructSlot = S0, S1 is S0 + 1,
    emit_micro(make_struct, fid(FID), arity(Arity), reg(StructSlot),
               pc(PC1), fail, I0, Ia, _),
    current_pc(Ia, PC1),
    build_struct_args(0, Arity, StructSlot, Stream0, Stream1, RMap0, RMap1, S1, S2, Ia, I2).

build_struct_args(Idx, Arity, _, Stream, Stream, RMap, RMap, S, S, I, I) :-
    Idx >= Arity, !.
build_struct_args(Idx, Arity, StructSlot, Stream0, Stream2, RMap0, RMap2, S0, S2, I0, I2) :-
    parse_build_term(Stream0, Stream1, ArgSlot, RMap0, RMap1, S0, S1, I0, Ia),
    emit_micro(set_arg, reg(StructSlot), index(Idx), reg(ArgSlot),
               pc(NextPC), fail, Ia, Ib, _),
    current_pc(Ib, NextPC),
    Idx1 is Idx + 1,
    build_struct_args(Idx1, Arity, StructSlot, Stream1, Stream2, RMap1, RMap2, S1, S2, Ib, I2).

% Collect par / tail arguments
collect_call_stream([spawn(Pred) | Rest], [], Pred, spawn, Rest, RMap, RMap, S, S, I, I) :- !.
collect_call_stream([execute(Pred) | Rest], [], Pred, execute, Rest, RMap, RMap, S, S, I, I) :- !.

collect_call_stream([out_value(Reg, _) | Rest], [Slot | Slots], Pred, Kind, Rem, RMap0, RMap2, S0, S2, I0, I2) :- !,
    lookup_reg(Reg, RMap0, Slot),
    collect_call_stream(Rest, Slots, Pred, Kind, Rem, RMap0, RMap2, S0, S2, I0, I2).

collect_call_stream([out_variable(Reg, _) | Rest], [NewSlot | Slots], Pred, Kind, Rem, RMap0, RMap2, S0, S2, I0, I2) :- !,
    NewSlot = S0, S1 is S0 + 1,
    bind_reg(Reg, NewSlot, RMap0, RMap1),
    collect_call_stream(Rest, Slots, Pred, Kind, Rem, RMap1, RMap2, S1, S2, I0, I2).

collect_call_stream([out_nil(_) | Rest], [NewSlot | Slots], Pred, Kind, Rem, RMap0, RMap2, S0, S2, I0, I2) :- !,
    NewSlot = S0, S1 is S0 + 1,
    emit_micro(put_nil, empty, empty, reg(NewSlot), pc(NextPC), fail, I0, Ia, _),
    current_pc(Ia, NextPC),
    collect_call_stream(Rest, Slots, Pred, Kind, Rem, RMap0, RMap2, S1, S2, Ia, I2).

collect_call_stream([out_constant(C, _) | Rest], [NewSlot | Slots], Pred, Kind, Rem, RMap0, RMap2, S0, S2, I0, I2) :-
    integer(C), !,
    NewSlot = S0, S1 is S0 + 1,
    emit_micro(put_int, integer(C), empty, reg(NewSlot),
               pc(NextPC), fail, I0, Ia, _),
    current_pc(Ia, NextPC),
    collect_call_stream(Rest, Slots, Pred, Kind, Rem, RMap0, RMap2, S1, S2, Ia, I2).

collect_call_stream([out_constant(C, _) | Rest], [NewSlot | Slots], Pred, Kind, Rem, RMap0, RMap2, S0, S2, I0, I2) :-
    atom(C), !,
    func_id(C, FID),
    NewSlot = S0, S1 is S0 + 1,
    emit_micro(put_int, fid(FID), empty, reg(NewSlot),
               pc(NextPC), fail, I0, Ia, _),
    current_pc(Ia, NextPC),
    collect_call_stream(Rest, Slots, Pred, Kind, Rem, RMap0, RMap2, S1, S2, Ia, I2).

collect_call_stream([out_list(_) | Rest0], [ListSlot | Slots], Pred, Kind, Rem, RMap0, RMap2, S0, S2, I0, I2) :- !,
    parse_build_list(Rest0, Rest1, ListSlot, RMap0, RMap1, S0, S1, I0, Ia),
    collect_call_stream(Rest1, Slots, Pred, Kind, Rem, RMap1, RMap2, S1, S2, Ia, I2).

emit_call_micro(_, _, Builtin/3, 3, [S0, S1, OutS], _, RestBody, Slot, Slot, I0, I1) :-
    member(Builtin-OpName, ['__add__'-add, '__sub__'-sub, '__mul__'-mul, '__div__'-div, '__mod__'-mod]), !,
    body_next_pc(RestBody, I0, NextPC),
    emit_micro(OpName, reg(S0), reg(S1), reg(OutS), NextPC, fail, I0, I1, _).

emit_call_micro(_, _, '__inc__'/2, 2, [S0, OutS], _, RestBody, Slot, Slot, I0, I1) :-
    body_next_pc(RestBody, I0, NextPC),
    emit_micro(add_i, reg(S0), integer(1), reg(OutS), NextPC, fail, I0, I1, _), !.
emit_call_micro(_, _, '__dec__'/2, 2, [S0, OutS], _, RestBody, Slot, Slot, I0, I1) :-
    body_next_pc(RestBody, I0, NextPC),
    emit_micro(sub_i, reg(S0), integer(1), reg(OutS), NextPC, fail, I0, I1, _), !.

emit_call_micro(_, Kind2, PredKey, Arity, ArgSlots, EntryMap, RestBody, Slot, Slot, I0, I1) :-
    member(PredKey-TargetPC, EntryMap), !,
    emit_tpl_pool(ArgSlots, I0, Ia, TplBase),
    (   Kind2 == execute
    ->  emit_micro(jump, pc(TargetPC), arity(Arity), tpl(TplBase),
                   done, fail, Ia, I1, _)
    ;   body_next_pc(RestBody, Ia, NextPC),
        emit_micro(spawn, pc(TargetPC), arity(Arity), tpl(TplBase),
                   NextPC, fail, Ia, I1, _)
    ).

emit_call_micro(_, Kind2, PredKey, _, _, EntryMap, RestBody, Slot, Slot, I0, I1) :-
    \+ member(PredKey-_, EntryMap), !,
    (   Kind2 == execute
    ->  emit_micro(put_nil, empty, empty, Slot, done, fail, I0, I1, _)
    ;   body_next_pc(RestBody, I0, NextPC),
        emit_micro(put_nil, empty, empty, Slot, NextPC, fail, I0, I1, _)
    ).

body_next_pc([], _, done) :- !.
body_next_pc([proceed | _], _, done) :- !.
body_next_pc(_, I, pc(NextPC)) :-
    current_pc(I, Cur),
    NextPC is Cur + 1.
% ---------------------------------------------------------------------
% Query
% ---------------------------------------------------------------------
compile_query(Query, EntryMap, H0, HFinal, I0, IFinal, QueryDict) :-
    term_variables(Query, QVars),
    length(QVars, NumQVars),
    findall(Name, (member(V, QVars), format(atom(Name), '~w', [V])), QNames),
    numbervars(Query, 0, NumQVars),
    functor(Query, Name, Arity),
    member((Name/Arity)-TargetPC, EntryMap),
    Query =.. [_ | Args],
    query_args_to_heap(Args, H0, HFinal, CallArgNodes),
    findall(Node, (
                between(0, NumQVars, VIdx),
                VIdx < NumQVars,
                nth0(ArgPos, Args, '$VAR'(VIdx)),
                nth0(ArgPos, CallArgNodes, Node)
            ), QVarNodes),
    IFinal = I0,
    QueryDict = _{
                    query_entry_pc: TargetPC,
                    init_call_args: CallArgNodes,
                    num_query_vars: NumQVars,
                    query_var_names: QNames,
                    query_var_nodes: QVarNodes
                }.

query_args_to_heap([], H, H, []).
query_args_to_heap(['$VAR'(VIdx) | As], H0, H2, [Node | Ns]) :- !,
    tag_var(T), alloc_heap_node(T, VIdx, 0, -1, -1, H0, H1, Node),
    query_args_to_heap(As, H1, H2, Ns).
query_args_to_heap('[|]'(Elem, As), H0, H2, [0 | Ns]) :- Elem == [], !,
    query_args_to_heap(As, H0, H2, Ns).
query_args_to_heap('[|]'('[|]'(H, T), As), H0, H3, [Node | Ns]) :- !,
    query_args_to_heap([H, T], H0, H1, [HN, TN]),
    tag_struct(TS), fid_cons(FC),
    alloc_heap_node(TS, FC, 2, HN, TN, H1, H2, Node),
    query_args_to_heap(As, H2, H3, Ns).
query_args_to_heap([Int | As], H0, H2, [Node | Ns]) :- integer(Int), !,
    tag_int(T), alloc_heap_node(T, Int, 0, -1, -1, H0, H1, Node),
    query_args_to_heap(As, H1, H2, Ns).

merge_dicts([], _{}).
merge_dicts([D|Ds], Out) :- merge_dicts(Ds, Rest), put_dict(D, Rest, Out).
gir_run(GirFile, Query, StepsPerFrame, Response) :-
    compile_gir_file(GirFile, Query, StepsPerFrame, Payload),
    tcp_socket(Socket),
    tcp_connect(Socket, '127.0.0.1':9999),
    tcp_open_socket(Socket, StreamPair),
    json_write_dict(StreamPair, Payload, [width(0)]),
    nl(StreamPair),
    flush_output(StreamPair),
    json_read_dict(StreamPair, Response),
    close(StreamPair),
    format('Status: ~w | Steps: ~w | Contexts: ~w | Time: ~w ms~n',
           [Response.status, Response.steps, Response.contexts, Response.elapsed_ms]),
    format('Bindings: ~w~n', [Response.bindings]).
