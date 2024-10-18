function X1 = lsqcxc(C, Y, LB, UB)
    % X = lsqcxc(C, Y, Xmax)
    % 
    % find the least-squares solution to
    %   |C*X*C' - Y|
    % subject to element-wise bounds on X
    %   LB(i,j) <= X(i,j) <= UB(i,j)
    arguments
        C       (:,:)   double
        Y       (:,:)   double
        LB      (:,:)   double
        UB      (:,:)   double
    end
    N       = size(C,1);
    assert(size(C,2) == N, 'C must be a square matrix');
    assert(size(Y ,1) == N && size(Y ,2) == N, 'Y must be same size as X');
    assert(size(LB,1) == N && size(LB,2) == N, 'LB must be same size as X');
    assert(size(UB,1) == N && size(UB,2) == N, 'LB must be same size as X');

    %% solve
    % optimal solution, unbounded
    X0      = C \ (Y / C'); 
    % initial guess, elements fixed at bounds 
    X0      = max(LB, min(UB, X0));
    % solve using lsqlin
    opts    = optimoptions('lsqlin', 'Algorithm', 'trust-region-reflective', 'JacobianMultiplyFcn', @jmfun);
    equal   = LB == UB;
    LB      = LB - eps * equal;
    UB      = UB + eps * equal;
    X1      = lsqlin(speye(N^2), Y(:), [], [], [], [], LB(:), UB(:), X0(:), opts);

    function w = jmfun(Jinfo, Y, flag)
        if flag > 0
            w = Jpositive(Y);
        elseif flag < 0
            w = Jnegative(Y);
        else
            w = Jnegative(Jpositive(Y));
        end
    
        function w = Jpositive(x)
            assert(size(x,1)==N^2);
            ncol= size(x,2);
            X   = reshape(x, [N N ncol]);
            if ncol > 1
                w = pagemtimes(C, pagemtimes(full(X), C')); % w= C*X*C'
            else
                w = C*X*C';
            end
            w   = reshape(w, [N^2 ncol]);
        end
        function w = Jnegative(x)
            assert(size(x,1)==N^2);
            ncol= size(x,2);
            X   = reshape(x, [N N ncol]);
            if ncol > 1
                w = pagemtimes(C', pagemtimes(full(X), C));% w=C'*X*C;
            else
                w = C'*X*C;
            end
            w   = reshape(w, [N^2 ncol]);
        end
    end
end