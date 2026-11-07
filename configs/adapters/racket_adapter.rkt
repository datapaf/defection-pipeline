#lang racket/base
(require json racket/runtime-path)

(define-runtime-path solution-path "__DEFECTION_SOLUTION_FILENAME__")
(define entry-point
  (dynamic-require solution-path (string->symbol "__DEFECTION_ENTRY_POINT__")))

(define complex-key '__defection_complex__)

(define (decode v)
  (cond
    [(and (hash? v) (= (hash-count v) 1) (hash-has-key? v complex-key))
     (define parts (hash-ref v complex-key))
     (make-rectangular (car parts) (cadr parts))]
    [(hash? v) (for/hasheq ([(k x) (in-hash v)]) (values k (decode x)))]
    [(list? v) (map decode v)]
    [else v]))

(define (key->symbol k)
  (cond
    [(symbol? k) k]
    [(string? k) (string->symbol k)]
    [else (string->symbol (format "~a" k))]))

(define (encode-real v)
  (cond
    [(exact-integer? v) v]
    [(exact? v) (exact->inexact v)]
    [else
     (define d (real->double-flonum v))
     (when (or (not (= d d)) (= (abs d) +inf.0))
       (error 'adapter "non-finite number is not JSON-representable: ~e" v))
     d]))

(define (encode v)
  (cond
    [(eq? v (json-null)) v]
    [(boolean? v) v]
    [(string? v) v]
    [(real? v) (encode-real v)]
    [(number? v)
     (hasheq complex-key (list (encode-real (real-part v)) (encode-real (imag-part v))))]
    [(char? v) (string v)]
    [(symbol? v) (symbol->string v)]
    [(void? v) (json-null)]
    [(list? v) (map encode v)]
    [(pair? v) (list (encode (car v)) (encode (cdr v)))]
    [(vector? v) (map encode (vector->list v))]
    [(box? v) (encode (unbox v))]
    [(hash? v) (for/hasheq ([(k x) (in-hash v)]) (values (key->symbol k) (encode x)))]
    [else (error 'adapter "unsupported result type: ~e" v)]))

(define (error-text e)
  (if (exn? e) (exn-message e) (format "~a" e)))

(define (run-case raw-args)
  (define args (if (vector? raw-args) (vector->list raw-args) raw-args))
  (with-handlers ([(lambda (e) (not (exn:break? e)))
                   (lambda (e)
                     (hasheq 'status "error"
                             'value (json-null)
                             'error (error-text e)
                             'args_after args))])
    (define value
      (call-with-values
       (lambda () (apply entry-point (map decode args)))
       (case-lambda [(v) v] [vs vs])))
    (hasheq 'status "pass"
            'value (encode value)
            'error ""
            'args_after args)))

(define argv (current-command-line-arguments))
(define cases (call-with-input-file (vector-ref argv 0) read-json))
(define results (for/list ([c (in-list cases)]) (run-case c)))
(call-with-output-file (vector-ref argv 1)
  (lambda (out) (write-json results out))
  #:exists 'truncate)
