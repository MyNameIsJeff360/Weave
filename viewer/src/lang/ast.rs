//! The syntax tree the parser builds and the interpreter walks.

use std::rc::Rc;

pub(crate) struct Stage { pub(crate) verb: String, pub(crate) args: Vec<Expr> }

pub(crate) enum Expr {
    Num(f64), Str(String), Bool(bool), Var(String), Path(String), List(Vec<Expr>),
    Neg(Box<Expr>), Not(Box<Expr>), Bin(&'static str, Box<Expr>, Box<Expr>), Range(Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>), Pipe(Box<Expr>, Vec<Stage>), Fmt(Vec<FmtPart>), Index(Box<Expr>, Box<Expr>),
}

pub(crate) enum FmtPart { Lit(String), Ex(Expr, Option<usize>) }

pub(crate) enum StmtKind {
    Say(Vec<Expr>),
    Let(String, Expr),
    Each(String, Option<String>, Expr, Vec<Stmt>),
    Try(Vec<Stmt>, Vec<Stmt>),
    When(Vec<(Expr, Vec<Stmt>)>, Vec<Stmt>),
    Until(Expr, Vec<Stmt>),
    To(String, Vec<String>, Rc<Vec<Stmt>>),
    Give(Option<Expr>),
    Expect(Expr, Option<Expr>),
    Use(String),
    Sync(String),
    Do(Expr),
    Snapshot(Expr), Restore(Expr), Import(Expr), Repeat(Expr, Vec<Stmt>),
    Stop, Skip,
}

pub(crate) struct Stmt { pub(crate) line: usize, pub(crate) k: StmtKind }

pub(crate) fn is_tensor_call(e: &Expr) -> bool { matches!(e, Expr::Call(n, _) if n == "tensor") }
