function d = lsqCDCnonneg(C, Y, maxiter)
    % solve a least-squares optimisation problem of the form
    %   C * diag(d) * C' = Y
    % with non-negative d
    arguments
        C       (:,:)
        Y       (:,:)
        maxiter (1,1)   = 1000
    end

    M       = size(C,1);
    N       = size(C,2);
    assert(isequal(size(Y), [M M]), 'Y must be size %d x %d', M, M);

    %% ensure Hermitian Y
    Y       = 1/2*(Y+Y');
    Ynorm   = norm(Y,'fro')^2;

    %% define objective function
    function [f, grad] = objective(x)
        D   = diag(x);
        G   = C*D*C' - Y;
        f   = norm(G, 'fro')^2/Ynorm;
        grad= diag(2*C'*G*C)/Ynorm;
        %grad= 2*dot(C, G*C, 1)/Ynorm;
        grad= grad(:);
    end

    %% solve system with L-BFGS-B
    % lower bound: entries of d must be positive
    lb              = zeros(N,1);% there is no upper bound
    ub              = +inf(N,1); % there is no upper bound
    % define options
    opts            = struct();
    opts.x0         = lb(:);    % initial condition
    opts.maxIts     = maxiter;  % maximum number of iterations 
    opts.pgtol      = 1e-10;     % tolerance for convergence
    opts.factr      = 1e1;  % see lbfgsb source code. "1e1 for high accuracy"
    opts.m          = 10;% Number of limited-memory vectors to use in the algorithm
    % invoke solver
    [d,res1,info]   = lbfgsb(@objective, lb(:), ub(:), opts);
    fprintf('final residual:  %10.3g\n', res1);
    disp(info);
end


