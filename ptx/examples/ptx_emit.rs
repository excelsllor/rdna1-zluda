//! Offline ptx -> LLVM translation check.
//!
//! `ptx_lint` only exercises the *parser*; the passes in `ptx::to_llvm_module`
//! (in particular `replace_instructions_with_functions`, which has to build a
//! well-typed call for every `mma.sync` / `movmatrix` variant) can still fail on
//! a construct that parses fine.  This tool runs the whole translation the way
//! the ZLUDA runtime does and prints the pass that failed, so a new instruction
//! shim can be validated without a GPU run.
//!
//! Usage: cargo run -p ptx --release --example ptx_emit -- <dump.ptx> [out.ll]

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: ptx_emit <dump.ptx> [out.ll]");
        std::process::exit(2);
    }
    let text = match std::fs::read_to_string(&args[1]) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("cannot read {}: {e}", args[1]);
            std::process::exit(2);
        }
    };
    let ast = ptx_parser::parse_module_unchecked(&text);
    println!(
        "parsed: {} directives, {} invalid",
        ast.directives.len(),
        ast.invalid_directives
    );
    let attributes = ptx::Attributes {
        clock_rate: 1_700_000,
        isa_version: 1010,
    };
    let mut last_pass = String::from("<none>");
    let module = ptx::to_llvm_module(ast, attributes, |pass| last_pass = pass.to_owned());
    match module {
        Ok(module) => {
            let ir_msg = module.llvm_ir.print_module_to_string();
            let ir = ir_msg.to_str().to_string();
            let verified = match module.llvm_ir.verify() {
                Ok(()) => "verified".to_string(),
                Err(e) => format!("VERIFY FAILED: {e}"),
            };
            println!(
                "translated ok: last pass {last_pass}, llvm ir {} bytes, {verified}",
                ir.len()
            );
            if args.len() > 2 {
                std::fs::write(&args[2], ir).unwrap();
            }
        }
        Err(e) => {
            println!("TRANSLATION FAILED in pass {last_pass}: {e:?}");
            std::process::exit(1);
        }
    }
}
