function x0 = lsqlineq(CtC, Ctd, A, b, lb, ub, opts)
    % x0 = lsqlineq(CtC, Ctd, A, b)
    %
    % solve linear least squares problem with equality constraint for large
    % systems using a Lagrange multiplier method. complex solutions are
    % supported.
    %
    %   minimise ||C*x - d|| subject to A*x = b
    %
    % Input:
    %   CtC         design matrix C'C
    %   Ctd         observation vector C'd
    %   A           constraint matrix
    %   b           constraint vector
    % Output:
    %   x0          solution
    arguments
        CtC         (:,:)   double
        Ctd                 double
        A           (:,:)   double
        b           (:,:)   double
        lb          (:,1)   double = []
        ub          (:,1)   double = []
        opts        (1,1)   optim.options.Quadprog = optimoptions('quadprog', 'Algorithm', 'trust-region-reflective')
    end
    n_variables  = size(CtC, 2);
    n_constraints= size(A, 1);
    n_columns    = size(Ctd, 2:ndims(Ctd));

    %% check consistency if constraints are active
    if n_constraints > 0
        assert(size(A,2) == n_variables  , 'size(A,1) must match size(CtC,2)');
        assert(size(b,1) == n_constraints, 'size(A,1) must match size(b,1)');
        assert(size(b,2) == size(Ctd,2) || size(b,2) == 1, 'b must be column vector or matrix where size(b,2) == size(Ctd,2)');
        if size(b,2) == 1
            b       = repmat(b, [1 n_columns]);
        end
    end

    %% solve using Lagrange multipler technique
    Sigma       = [2*CtC A'; A sparse(n_constraints,n_constraints)];
    y           = [2*Ctd;           b];

    if ~isempty(lb) || ~isempty(ub)
        % use quadprog for bounded problem
        assert(n_columns == 1, 'Y must be a column vector for problem with bound constraints');
        if isempty(lb)
            lb      = -inf(n_variables,1);
        end
        if isempty(ub)
            ub      = +inf(n_variables,1);
        end
        assert(length(lb)== n_variables, 'length(lb) must match number of variables in x');
        assert(length(ub)== n_variables, 'length(ub) must match number of variables in x');
        lb0         = [lb; -inf(n_constraints,1)];
        ub0         = [ub; +inf(n_constraints,1)];
        % initial guess
        x0          = Sigma \ y;
        % solution with quadprog
        x0          = quadprog(Sigma, -y, [], [], [], [], lb0, ub0, x0, opts);
    else
        % solve using mldivide for unbounded problem
        if isequal(n_columns, 1)
            x0      = Sigma \ y;
        else
            x0      = pagemldivide(full(Sigma), y);
        end
    end

    % remove Lagrange multiplier variable
    x0          = x0(1:n_variables,:);
    x0          = reshape(x0, [n_variables n_columns]);
end