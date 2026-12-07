use std::env;
use std::fs;

fn main() {
    let path = env::args().nth(1).expect("usage: check_ptx <file.ptx>");
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("read error: {e}");
            std::process::exit(2);
        }
    };
    match ptx_parser::parse_module_checked(&text) {
        Ok(module) => println!(
            "OK directives={} invalid_directives={}",
            module.directives.len(),
            module.invalid_directives
        ),
        Err(errors) => {
            println!("ERR count={}", errors.len());
            for error in errors.iter().take(12) {
                println!("{error:?}");
            }
        }
    }
}
