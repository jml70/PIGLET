function d = lsqcdc(C, Y, nonneg)
    % solve a least-squares optimisation problem of the form
    %   C * diag(d) * C' = Y
    % 
    arguments
        C       (:,:)
        Y       (:,:)
        nonneg  (1,1) logical = false
    end

    M       = size(C,1);
    N       = size(C,2);
    assert(isequal(size(Y), [M M]), 'Y must be size %d x %d', M, M);

    %% QR decomposition
    [Q,R]   = qr(C);
    Ytilde  = Q'*Y*Q;
    %[U,S,V]  = svd(C);
    %R        = S*V';
    %Ytilde   = U'*Y*U;
    
    %% formulate problem as A*b = y
    A       = zeros(M^2, N);
    for n = 1 : N
        %D       = sparse(n, n, 1, N, N);
        %CDC     = C(:,n)*C(:,n)';%C*D*C';
        %A(:,n)  = CDC(:);
        RDR     = R(:,n)*R(:,n)';
        A(:,n)  = RDR(:);
    end

    %% solve system
    Ar      = real(A);
    Ai      = imag(A);
    Yr      = real(Ytilde);
    Yi      = imag(Ytilde);
    if nonneg
        d   = lsqnonneg([Ar;Ai], [Yr(:); Yi(:)]);
    else
        d   = pinv([Ar;Ai])*[Yr(:);Yi(:)];% lsqminnorm([Ar;Ai], [Yr(:); Yi(:)]);
    end
end
